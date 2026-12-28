#!/usr/bin/env python3
"""Runs one case of mip-torture's integration suite on an installed copy of this port:

  python3 integration/run.py --target rust --adapter .../tools/integration/adapter.py \
      --prefix PREFIX --revision SHA --tier periodic --out DIR     # in mip-torture

PREFIX is what `tools/install.sh --prefix PREFIX` made. The suite's clients are taken from
integration/ in the working directory. This file adds the backend checks, the package
consumers and the reasons why a case can't run. It prints one JSON object and downloads
nothing: run `cargo fetch` in tools/integration/highs-sys beforehand.

  HIGHS_RS_CALLBACKS   highs-rs-callbacks, by default in target/release
  HIGHS_RS_PYTHON      a Python with numpy, and with cvxpy and ortools for their cases
  HIGHS_RS_SITE        the directory that holds this port's highspy, installed from its wheel

A client passes only if every HiGHS library that the dynamic linker loaded is this one. The
isolation case has OR-Tools' library too, and checks which of the two answers.
"""

import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITE = Path.cwd() / 'integration'
CASE, WORK = sys.argv[1], Path(sys.argv[2]).resolve()
MODELS = Path(os.environ['MT_INTEGRATION_MODELS'])
THREADS = os.environ['MT_INTEGRATION_THREADS']
PREFIX = Path(os.environ.get('MT_INTEGRATION_PREFIX') or '/nonexistent')
LIB = PREFIX / 'lib'
SMALL = [str(MODELS / 'small.mps'), THREADS]

NOT_PORTED = {
    'cmake.build': 'Cargo builds the port, so there is no CMake build tree to find a package in',
    'cmake.fetch': 'the port has no CMake target to build from source',
    'cmake.subproject': 'the port has no CMake target to build from source',
    'no-extras': 'HiPO is part of the port and cannot be left out of a build',
}


class Stop(Exception):
    """The status and the reason of a case that doesn't pass."""


def need(path, what):
    if not path or not Path(path).exists():
        raise Stop('blocked', f'{what} is missing: {path}')
    return str(path)


def tool(name, *places):
    return need(shutil.which(name) or next((p for p in places if os.path.exists(p)), None), name)


def run(command, env=None, cwd=None, build=False):
    """Its output. A build that fails, or a client that exits nonzero, ends the case."""
    done = subprocess.run([str(c) for c in command], env={**os.environ, **(env or {})}, cwd=cwd or WORK,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    print('$', *command, '\n' + done.stdout, file=sys.stderr)
    if done.returncode:
        last = (done.stdout.strip().splitlines() or ['no output'])[-1]
        raise Stop('fail', f'{"build" if build else "client"} exit {done.returncode}: {last[:300]}')
    return done.stdout


def client(command, expected, env=None, other=None):
    """Runs a client, and returns its last line and the HiGHS library that it loaded."""
    trace = WORK / 'ld'
    out = run(command, {'LD_DEBUG': 'libs', 'LD_DEBUG_OUTPUT': str(trace), **(env or {'LD_LIBRARY_PATH': str(LIB)})})
    loaded = set()
    for file in glob.glob(f'{trace}.*'):
        for path in re.findall(r'calling init: (\S+)', Path(file).read_text(errors='replace')):
            if re.search(r'libhighs|/highspy/_core', path):
                loaded.add(os.path.realpath(path))
        os.unlink(file)
    if other:
        if not any(other in path for path in loaded):
            raise Stop('fail', f'{other} was not loaded beside {expected}')
        loaded = {path for path in loaded if other not in path}
    if loaded != {os.path.realpath(expected)}:
        raise Stop('fail', f'loaded {sorted(loaded) or "no HiGHS library"}, not {expected}')
    return out.strip().splitlines()[-1], identity(expected)


def identity(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    if b'highs/src/mip/highs_lp_solve.rs' not in data:  # in its panic messages
        raise Stop('fail', f'{path} is not this port')
    return f'{path} sha256:{hashlib.sha256(data).hexdigest()[:16]}'


def suite_client(command, expected, env=None):
    line, solver = client([*command, MODELS, CASE], expected, env)
    if not line.startswith(f'PASS {CASE} '):
        raise Stop('fail', f'no PASS line: {line[:300]}')
    return line, solver


def library():
    return need(LIB / 'libhighs.so', 'the C library (tools/install.sh)')


def python():
    return need(os.environ.get('HIGHS_RS_PYTHON'), 'HIGHS_RS_PYTHON')


def highspy():
    """The module and the environment in which Python finds it before any other highspy."""
    site = Path(need(os.environ.get('HIGHS_RS_SITE'), 'HIGHS_RS_SITE')).resolve()
    core = glob.glob(f'{site}/highspy/_core*.so')
    return need(core and core[0], 'highspy/_core'), {'PYTHONPATH': str(site), 'PYTHONDONTWRITEBYTECODE': '1'}


def backend(kind, solver):
    """The highs executable on one model, stopped by gdb at each LP solve.

    HiGHS doesn't log which solver ran on the LP of a MIP, and with several threads the
    analytic centre runs IPX beside it. So the stack has to show who asked for the solve.
    """
    highs = need(PREFIX / 'bin/highs', 'the executable (tools/install.sh)')
    gdb = tool('gdb')
    mip = kind == 'mip'
    options = WORK / 'options'
    options.write_text(f'presolve = off\nthreads = {THREADS}\n{"mip_lp_solver" if mip else "solver"} = {solver}\n')
    entries = {'simplex': 'highs::simplex::h_app::solve_lp_simplex',
               'ipx': 'highs::ipm::ipx_wrapper::solve_lp_ipx',
               'hipo': 'highs::ipm::ipx_wrapper::hipo::solve_hipo',
               'pdlp': 'highs::pdlp::cupdlp_wrapper::solve_lp_cupdlp'}
    script = WORK / 'gdb'
    script.write_text('set pagination off\nset confirm off\nset debuginfod enabled off\nset print frame-arguments none\n' +
                      ''.join(f'break {f}\ncommands\nsilent\necho \\nENTRY {name}\\n\nbt 60\necho END\\n\ncontinue\nend\n'
                              for name, f in entries.items()) + 'run\n')
    out = run([gdb, '-q', '-batch', '-nx', '-x', script, '--args', highs, '--options_file', options,
               MODELS / ('root.mps' if mip else 'small.mps')])
    if len(re.findall(r'^Breakpoint \d+ at ', out, re.M)) != len(entries) or 'exited normally' not in out:
        raise Stop('fail', 'gdb found not every solver entry, or the solver did not exit normally')
    reached = [name for name, stack in re.findall(r'^ENTRY (\w+)\n(.*?)^END$', out, re.M | re.S)
               if not mip or 'highs_lp_solve.rs' in stack]
    if not reached or set(reached) != {solver}:
        raise Stop('fail', f'asked for {solver}, but the {kind} relaxation was solved by {reached or "none of them"}')
    status = re.search(r'^(?:Model status +:|  Status +)\s*(.+?)\s*$', out, re.M)
    value = re.search(r'^(?:Objective value +:|  Primal bound +)\s*(\S+)', out, re.M)
    if not status or not value or status[1] != 'Optimal':
        raise Stop('fail', f'status {status and status[1]}')
    optimum = -15 if mip else 65
    if abs(float(value[1]) - optimum) > (1e-4 if solver == 'pdlp' else 1e-6) * abs(optimum):
        raise Stop('fail', f'objective {value[1]}, not {optimum}')
    return f'Optimal {value[1]}; gdb: the {kind} relaxation entered {entries[solver]} {len(reached)}x and no other solver', \
        identity(highs)


def package():
    """small.mps through what a program finds in the installed prefix."""
    prefix, moved = PREFIX, CASE == 'cmake.moved'
    need(prefix / 'lib/cmake/highs/highs-config.cmake', 'the package (tools/install.sh)')
    if moved:
        prefix = WORK / 'moved'
        shutil.copytree(PREFIX, prefix, symlinks=True)
        # pkg-config's file names its prefix, as that of the C++ install does. CMake's must not
        for file in (prefix / 'lib/cmake').rglob('*.cmake'):
            if str(PREFIX) in file.read_text():
                raise Stop('fail', f'{file.name} names the prefix that it was installed to')
    if CASE == 'pkg-config':
        env = {'PKG_CONFIG_PATH': str(prefix / 'lib/pkgconfig')}
        flags = run([tool('pkg-config'), '--cflags', '--libs', 'highs'], env, build=True).split()
        if f'-L{prefix}/lib' not in flags:
            raise Stop('fail', f'pkg-config found another HiGHS: {flags}')
        run([tool('cc'), HERE / 'small.c', '-o', 'consumer', *flags, '-lm'], build=True)
        binary = WORK / 'consumer'
    else:
        out = run([tool('cmake'), '-S', HERE / 'cmake', '-B', WORK / 'build', f'-DCMAKE_PREFIX_PATH={prefix}',
                   '-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF'], build=True)
        if f'highs at {prefix}/lib' not in out:
            raise Stop('fail', 'CMake found another HiGHS')
        run(['cmake', '--build', WORK / 'build'], build=True)
        binary = WORK / 'build/consumer'
    # The consumer has to find the library without the prefix that it was moved from
    return client([binary, *SMALL], prefix / 'lib/libhighs.so', {'LD_LIBRARY_PATH': str(prefix / 'lib')})


def fortran():
    lib = library()
    run([tool('gfortran'), ROOT / 'compat/bindings/highs_fortran_api.f90', HERE / 'small.f90',
         '-o', 'consumer', lib], build=True)
    return client([WORK / 'consumer', *SMALL], lib)


def highs_sys():
    lib = library()
    env = {'PKG_CONFIG_PATH': str(LIB / 'pkgconfig')}
    run([tool('cargo'), 'build', '--offline', '--locked', '--manifest-path', HERE / 'highs-sys/Cargo.toml',
         '--target-dir', WORK / 'target'], env, build=True)
    return client([WORK / 'target/debug/consumer', *SMALL], lib)


def c():
    lib = library()
    run([tool('cc'), '-std=c11', '-O2', f'-I{PREFIX}/include/highs', SUITE / 'client.c', '-o', 'client', lib, '-lm'],
        build=True)
    line, solver = suite_client([WORK / 'client'], lib)
    if CASE == 'c.logging-callback':
        line += '; observed behaviour only: Highs_run holds the solver as &mut, so the getter in the callback ' \
                'breaks the aliasing rules of Rust and of compat/src/lib.rs'
    return line, solver


def cs():
    lib = library()
    dotnet = tool('dotnet', os.path.expanduser('~/.dotnet/dotnet'))
    env = {'DOTNET_CLI_TELEMETRY_OPTOUT': '1', 'DOTNET_NOLOGO': '1', 'DOTNET_ROOT': os.path.dirname(os.path.realpath(dotnet)),
           'LD_LIBRARY_PATH': str(LIB)}
    (WORK / 'client.csproj').write_text(f'''<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><UseAppHost>false</UseAppHost>
  <AllowUnsafeBlocks>true</AllowUnsafeBlocks><EnableDefaultCompileItems>false</EnableDefaultCompileItems></PropertyGroup>
  <ItemGroup><Compile Include="{SUITE}/Program.cs" /><Compile Include="{ROOT}/compat/bindings/highs_csharp_api.cs" /></ItemGroup>
</Project>
''')
    run([dotnet, 'build', '-c', 'Release', '-o', WORK / 'out', WORK / 'client.csproj'], env, build=True)
    return suite_client([dotnet, WORK / 'out/client.dll'], lib, env)


def py():
    core, env = highspy()
    return suite_client([python(), SUITE / 'client.py'], core, env)


def rust():
    binary = need(os.environ.get('HIGHS_RS_CALLBACKS') or ROOT / 'target/release/highs-rs-callbacks', 'highs-rs-callbacks')
    done = subprocess.run([binary, MODELS, CASE], stdout=subprocess.PIPE, text=True)
    line = (done.stdout.strip().splitlines() or ['no output'])[-1]
    if done.returncode or not line.startswith(f'PASS {CASE} '):
        raise Stop('unsupported' if done.returncode == 3 and line.startswith('UNSUPPORTED ') else 'fail', line)
    return line, identity(binary)


def cvxpy():
    core, env = highspy()
    (WORK / 'client.py').write_text('''
import sys
import cvxpy as cp
import numpy as np
x = cp.Variable(65)
ring = np.eye(65) + np.roll(np.eye(65), 1, axis=0)  # small.mps
problem = cp.Problem(cp.Minimize(cp.sum(x)), [ring @ x >= 2, x >= 0])
problem.solve(solver=cp.HIGHS, threads=int(sys.argv[1]), presolve='off')
assert problem.status == 'optimal' and abs(problem.value - 65) <= 1e-6, (problem.status, problem.value)
assert problem.solver_stats.solver_name == 'HIGHS'
print('cvxpy', cp.__version__, problem.status, problem.value)
''')
    run([python(), '-c', 'import cvxpy'], env)
    return client([python(), WORK / 'client.py', THREADS], core, env)


def isolation():
    """OR-Tools ships a HiGHS of its own. Neither may take over the other's."""
    core, env = highspy()
    (WORK / 'client.py').write_text('''
import sys
if sys.argv[1] == 'ortools':
    from ortools.linear_solver.python import model_builder
    import highspy
else:
    import highspy
    from ortools.linear_solver.python import model_builder


def ours():
    h = highspy.Highs()
    assert h.version() == '1.16.1' and highspy._core.__file__ == sys.argv[2], highspy._core.__file__
    for name in ('Highs', 'HighsLp', 'HighsModelStatus', 'HighsStatus', 'kHighsInf'):
        assert hasattr(highspy, name), name
    h.setOptionValue('output_flag', False)
    assert h.setOptionValue('threads', int(sys.argv[4])) == highspy.HighsStatus.kOk
    assert h.readModel(sys.argv[3]) == highspy.HighsStatus.kOk
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal and abs(h.getObjectiveValue() - 65) <= 1e-6


def theirs():
    m = model_builder.Model()
    x = [m.new_num_var(0, 1000, f'x{i}') for i in range(65)]
    for i in range(65):
        m.add(x[i] + x[i - 1] >= 2)
    m.minimize(sum(x))
    s = model_builder.Solver('highs')
    assert s.solver_is_supported()
    assert s.solve(m) == model_builder.SolveStatus.OPTIMAL and abs(s.objective_value - 65) <= 1e-6


for solve in (ours, theirs, ours):
    solve()
print(sys.argv[1], 'first: both solve to 65')
''')
    for first in ('ortools', 'highspy'):
        _, solver = client([python(), WORK / 'client.py', first, core, *SMALL], core, env, '/ortools/')
    return "highspy and OR-Tools' own HiGHS each solve to 65 in one process, imported in both orders", solver


def main():
    if CASE in NOT_PORTED:
        raise Stop('unsupported', NOT_PORTED[CASE])
    head, _, rest = CASE.partition('.')
    if head in ('lp', 'mip'):
        return backend(head, rest)
    if CASE in ('cmake.install', 'cmake.moved', 'pkg-config'):
        return package()
    cases = {'fortran': fortran, 'highs-sys': highs_sys, 'cvxpy': cvxpy, 'highspy-isolation': isolation}
    clients = {'c': c, 'cs': cs, 'py': py, 'rust': rust}
    if CASE in cases:
        return cases[CASE]()
    if head in clients and rest:
        return clients[head]()
    raise Stop('untested', 'this adapter has no check for the case')


try:
    revision = os.environ.get('MT_INTEGRATION_REVISION')
    found = subprocess.run(['git', '-C', ROOT, 'describe', '--always', '--dirty', '--abbrev=40', '--exclude=*'],
                           stdout=subprocess.PIPE, text=True).stdout.strip()
    if revision and revision != found:
        raise Stop('blocked', f'the checkout is at {found}, not {revision}')
    evidence, solver = main()
    result = dict(status='pass', evidence=evidence, solver=f'HiGHS Rust port {found or "of unknown revision"}, {solver}')
except Stop as stop:
    result = dict(status=stop.args[0], evidence=stop.args[1])
print(json.dumps(result))
sys.exit(result['status'] != 'pass')
