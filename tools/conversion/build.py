"""Build the CPU-only converter in a dedicated, pinned Radiance checkout."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess

URL = 'https://codeberg.org/StillDeadcode/radiance.git'
REV = '63965a4e2c146b131a54d2e28e8e4b3ab8fabc86'
MX = '8e0524c107197997137c91d12e1d15d702a24749'
TARGETS = ['rad-convert', 'rad-info', 'deepseek41', 'libavx', 'libref', 'libquant']


def adapt(root, name, before, after, count=1):
    path = root / name
    text = path.read_text()
    if text.count(before) != count:
        raise ValueError(f'Unexpected Radiance source in {name}')
    path.write_text('// Modified for Redgum 1214 checkpoint conversion only.\n' +
                    text.replace(before, after))


def add_reference(source, donor):
    # Use the upstream reference layout so rad-convert validates both native
    # expert planes. Extract the registration fragments from the pinned fork.
    shutil.copyfile(donor/'libref/ref_mxfp4.cpp', source/'libref/ref_mxfp4.cpp')
    registry = (donor/'libref/ref_registry.cpp').read_text()
    start = registry.index('extern "C" int ref_mxfp4_blocks_layout')
    end = registry.index('#define ROW_GGML', start)
    entry, = [l for l in registry.splitlines() if l.startswith('ROW_MXFP4("ref_moe_gemm_mxfp4"')]
    name = 'libref/ref_registry.cpp'
    adapt(source, name, '#define ROW_GGML', registry[start:end]+'#define ROW_GGML')
    adapt(source, name, 'SIMPLE("ref_entry_store"', entry+'\nSIMPLE("ref_entry_store"')
    shape = (donor/'libref/ref_shapes.cpp').read_text()
    start = shape.index('int ref_moe_gemm_mxfp4_shape(')
    end = shape.index('\n}',start)+2
    adapt(source, 'libref/ref_shapes.cpp', 'SHAPE_FN(moe_gemm) {',
          shape[start:end]+'\nSHAPE_FN(moe_gemm) {')
    adapt(source, 'libref/ref_ops.h', 'REF_OP_DECL(ref_moe_gemm_ggml);',
          'REF_OP_DECL(ref_moe_gemm_mxfp4);\nREF_OP_DECL(ref_moe_gemm_ggml);')
    schema = 'abi/rad_op_schemas.h'
    line, = [l for l in (source/schema).read_text().splitlines() if l.startswith('    { "moe_gemm",')]
    adapt(source, schema, '    { "moe_gemm_q",',
          line.replace('"moe_gemm"', '"moe_gemm_mxfp4"')+'\n    { "moe_gemm_q",')
    adapt(source, 'arch/common/rad_block_moe_q.h', 'return rad_decl_op(b, "moe_gemm",',
          'return rad_decl_op(b, c.expert_mx ? "moe_gemm_mxfp4" : "moe_gemm",')


def configure_source(source):
    adapt(source, 'core/runtime/cputail.cpp', '#include <immintrin.h>', '#include <x86intrin.h>')
    # Clang 18 crashes on OpenMP capture of structured bindings in the
    # sampler. Conversion never needs parallel sampling.
    with (source/'libref/CMakeLists.txt').open('a') as f:
        f.write('\n# Modified for Redgum conversion with Clang 18.\n'
                'if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")\n'
                '  set_source_files_properties(ref_sample.cpp PROPERTIES COMPILE_OPTIONS "-fno-openmp")\n'
                'endif()\n')
    # Only the declarations are used here. No inference kernels are needed.
    probe = '    DS_TRY(MoeQ::probe(b, nm, l, s, &s.cfg));'
    adapt(source, 'arch/deepseek41/deepseek41.cpp', probe,
          '    s.cfg.allow_mxfp4 = 1;\n' + probe, 2)
    moe = 'arch/common/rad_block_moe_q.h'
    adapt(source, moe, 'return c.expert_bf16 || c.expert_ggml;',
          'return c.expert_bf16 || c.expert_ggml || (c.allow_mxfp4 && c.expert_mx);')
    table = 'uint32_t edt[2] = { RAD_BF16, RAD_BF16 };'
    adapt(source, moe, table, table + '\n        if (c.allow_mxfp4 && c.expert_mx) '
          'edt[0] = edt[1] = RAD_FP4E2M1;')
    # Ensure deferred shard descriptors cannot provide any tensor payload.
    report = '    RAD_DEBUG("%s: %zu tensor(s), %s of data"'
    adapt(source, 'core/format/safetensors.cpp', report, '''    if (path.ends_with(".metadata-only.safetensors") &&
        mprotect(const_cast<uint8_t*>(map_), map_bytes_, PROT_NONE) != 0) {
        close();
        return RAD_E_IO;
    }
''' + report)
    # The on-disk writer clears shape fields beyond the logical rank.
    adapt(source, 'tools/rad_convert.cpp', 'ww.shape[i] = L.src.shape[i];',
          'ww.shape[i] = i < ww.rank ? L.src.shape[i] : 0;')


def fetch(repo, url, ref, revision):
    if not (repo / '.git').is_dir():
        subprocess.run(['git', 'init', '-q', repo], check=True)
    git = ['git', '-C', repo]
    if subprocess.run(git + ['cat-file', '-e', revision], stderr=subprocess.DEVNULL).returncode:
        subprocess.run(git + ['fetch', '--depth=1', url, ref], check=True)
    if subprocess.check_output(git + ['status', '--porcelain']).strip():
        raise RuntimeError('Expected a clean converter checkout')
    subprocess.run(git + ['checkout', '--detach', '-q', revision], check=True)
    return git


def build(root, jobs):
    if root.exists() and any(root.iterdir()) and not (root/".redgum-tools").is_file():
        raise ValueError("Please use an empty directory dedicated to the converter")
    root.mkdir(parents=True, exist_ok=True)
    (root/".redgum-tools").touch()
    git = fetch(root/'radiance', URL, 'refs/tags/v2.6.0', REV)
    fetch(root/'donor', 'https://codeberg.org/Hero422/radiance.git', MX, MX)
    source = root / 'converter-src'
    if not source.exists():
        source.mkdir()
        # Export only the committed tree. Keep the upstream license and notices.
        with subprocess.Popen(git + ['archive', REV], stdout=subprocess.PIPE) as archive:
            subprocess.run(['tar', '-x', '-C', source], stdin=archive.stdout, check=True)
        if archive.returncode:
            raise RuntimeError('Could not export Radiance')
        configure_source(source)
        add_reference(source, root/"donor")
        (source / '.redgum-version').write_text(REV + MX + '-1')
    if (source / '.redgum-version').read_text() != REV + MX + '-1':
        raise RuntimeError('Stale converter source, use a fresh tools directory')
    out = root / 'converter-build'
    subprocess.run(['cmake', '-G', 'Ninja', '-S', source, '-B', out,
                    '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG',
                    '-DRAD_WITH_HIP=OFF', '-DRAD_WITH_FFMPEG=OFF', '-DRAD_BUILD_TESTS=OFF'], check=True)
    subprocess.run(['cmake', '--build', out, '--parallel', str(jobs), '--target', *TARGETS], check=True)
    print('Converter ready in', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Dedicated tool directory on the model drive')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('Expected a positive job count')
    os.environ.setdefault('CC', 'clang')
    os.environ.setdefault('CXX', 'clang++')
    build(args.directory.resolve(), args.jobs)
