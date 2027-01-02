"""film.py TAG=SETTINGS.json ...   e.g.  film.py updo1=updo.json loose1=loose.json
Starts Unreal once, without a window, makes each film in turn and closes Unreal. Settings are looked for in HAIR_WORK, then beside this script.
UNREAL_EDITOR = full path of UnrealEditor.exe. --wait-only: an editor with ue_live.py is already waiting (for instance one a job queue started).
--command: only print the command that starts the editor, to hand to a job queue."""
import work
import os
import shutil
import subprocess
import sys
import time

W, S = work.W.as_posix(), work.HERE.as_posix()
args = sys.argv[1:]
editor = os.environ.get('UNREAL_EDITOR', 'UnrealEditor.exe')
cmd = [editor, f'{W}/uepd/HairPD.uproject', '-RenderOffscreen', '-unattended', '-nosplash', '-NoSound', '-UseFixedTimeStep', '-FPS=60',
       '-ResX=1280', '-ResY=720', f'-ExecCmds=py {S}/ue_live.py', f'-abslog={W}/live/unreal.log',
       '-ini:EditorSettings:[/Script/UnrealEd.EditorPerformanceSettings]:bThrottleCPUWhenNotForeground=False']
if '--command' in args:
    print(f'HAIR_WORK={W}\nHAIR_SCRIPTS={S}\n' + subprocess.list2cmdline(cmd))
    sys.exit()
films = [a.split('=') for a in args if not a.startswith('--')]
if not films:
    sys.exit(__doc__)
(work.W / 'live').mkdir(exist_ok=True)
nxt = work.W / 'live/next.txt'
nxt.unlink(missing_ok=True)
for tag, conf in films:
    if not (work.W / conf).exists():
        shutil.copy(work.HERE / conf, work.W / conf)
    (work.W / 'shots' / tag / 'finished').unlink(missing_ok=True)
    if (work.W / 'shots' / tag / 'film.bin').exists():
        sys.exit(f'shots/{tag} holds a film already, and guide points are added to the end of film.bin. Use a new tag.')
ue = None if '--wait-only' in args else subprocess.Popen(cmd, env={**os.environ, 'HAIR_WORK': W, 'HAIR_SCRIPTS': S, 'PYTHONUTF8': '1'})


def wait(done):
    while not done():
        if ue and ue.poll() is not None:
            sys.exit(f'Unreal closed early; see {W}/live/unreal.log')
        time.sleep(2)


for tag, conf in films:
    wait(lambda: not nxt.exists())
    nxt.write_text(f'{tag} {conf}')
    wait((work.W / 'shots' / tag / 'finished').exists)
    print(tag, 'filmed')
wait(lambda: not nxt.exists())
nxt.write_text('quit')
if ue:
    ue.wait()
if shutil.which('ffmpeg'):
    for tag, _ in films:
        d = work.W / 'shots' / tag
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', '30', '-i', str(d / 'f_%04d.png'), '-framerate', '30', '-i', str(d / 'b_%04d.png'), '-filter_complex', 'hstack',
                        '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(d / 'clip.mp4')], check=True)
