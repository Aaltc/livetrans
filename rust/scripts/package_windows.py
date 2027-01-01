"""Build the local Windows x64 portable distribution from an explicit inventory."""
from pathlib import Path
import hashlib, json, os, shutil, sys, zipfile
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent
SRC=REPO.parent/'LocalWhisper'
RT=SRC/'build/echo10-runtime/venv/Lib/site-packages'
import tomllib
VERSION=tomllib.loads((ROOT/'crates/livetrans-cpui-probe/Cargo.toml').read_text(encoding='utf8'))['package']['version']
if len(VERSION.split('.'))!=3 or not all(part.isdecimal() for part in VERSION.split('.')):
    raise ValueError('A stable x.y.z release version is required')
RELEASE='v'+VERSION
TITLE='LiveTrans '+RELEASE
OUT=ROOT/'target'/(RELEASE+'-release')
PKG=OUT/TITLE
LOG=ROOT/'evidence'/(RELEASE+'-final')
ZIP=SRC.parent/(TITLE+' Windows x64 正式发布包.zip')
REL=ROOT/'target/release'
# The portable CPU fallback loads the selected GGML weights via CT2.
# The separate whisper.cpp CPU bridges belong to development_plan only.
BRIDGE='echosub_whisper.dll vcomp140.dll'
# LiveMachine loads CAM++ in process. The standalone speaker CLI is a test tool.
WORKERS='livetrans-translation-worker.exe livetrans-whisper-worker.exe'
WORKER_CRT='msvcp140.dll vcruntime140.dll vcruntime140_1.dll'
# The VAD runtime is hosted by the desktop process and also imports MSVCP140_1.
DESKTOP_CRT=WORKER_CRT+' msvcp140_1.dll'
OPUS='model.bin config.json shared_vocabulary.json source.spm target.spm LICENSE'
SPEAKER='3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx LICENSE README.md'
SPEAKER_DLLS='onnxruntime.dll sherpa-onnx-c-api.dll'
# Silero uses the built-in CPU provider. No external providers are shipped.
VAD_DLLS='onnxruntime.dll'
NOTICES='miniaudio-LICENSE.txt Silero-VAD-LICENSE.txt Whisper-LICENSE.txt whisper.cpp-LICENSE.txt'
def release_files():
    groups={
        '':'LiveTrans.exe 使用说明.txt LICENSE.txt '+DESKTOP_CRT,
        'assets':'silero_vad_v6.onnx',
        'data/config/v1.0.0':'settings.json',
        'models/faster-whisper-base':'ggml-base.bin',
        'models/faster-whisper-large-v3-turbo':'ggml-large-v3-turbo.bin',
        'models/whisper-vulkan':BRIDGE,
        'models/opus-mt-en-zh':OPUS,
        'models/speaker':SPEAKER+' '+SPEAKER_DLLS,
        'runtime':'portable.json '+VAD_DLLS,
        'runtime/bin':WORKERS+' '+WORKER_CRT,
        'licenses':NOTICES+' HarmonyOS-Sans.txt ONNX-Runtime.txt ONNX-ThirdPartyNotices.txt '
            'sherpa-onnx.txt CTranslate2-LICENSE.txt ruy-LICENSE.txt cpu_features-LICENSE.txt '
            'spdlog-LICENSE.txt Rust-third-party-licenses.txt THIRD_PARTY_NOTICES.txt',
    }
    return {(Path(folder)/name).as_posix() for folder,names in groups.items() for name in names.split()}
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,rel):
    dest=PKG/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():raise FileNotFoundError(path)
    shutil.copyfile(path,dest)
def group(source,target,names):
    for name in names.split():put(source/name,Path(target)/name)
def default_settings():
    return json.dumps(dict(desktop=dict(align=0,audioSource='system',bounds=[],color=4294967295,height=0.0,mode=0,opacity=.75,remember=True,size=30,theme=0,tray=True,width=860),engine=dict(overlapSeconds=1.0,schemaVersion='1.0.0',selectedModelId='base',threads=4,updateIntervalSeconds=2.0,windowSeconds=5.0),format='EchoSub/settings/v1.0.0',version='1.0.0'),ensure_ascii=False)
def stage():
    PKG.mkdir(parents=True,exist_ok=False)
    base='faster-whisper-base'
    large='faster-whisper-large-v3-turbo'
    # CT2 consumes the complete FP16 weights shared with the other CPU backend.
    for directory,ggml,expected in [
        (base,'ggml-base.bin','60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe'),
        (large,'ggml-large-v3-turbo.bin','1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69')]:
        path=SRC/'models'/directory/ggml
        if digest(path)!=expected:raise ValueError(f'Incorrect model: {path}')
        put(path,Path('models')/directory/ggml)
    group(SRC/'models/whisper-vulkan','models/whisper-vulkan',BRIDGE)
    group(SRC/'models/opus-mt-en-zh','models/opus-mt-en-zh',OPUS)
    group(SRC/'models/speaker','models/speaker',SPEAKER)
    info=PKG/'models/speaker/README.md'
    text=info.read_text(encoding='utf-8').replace('独立 Python 进程',' LiveTrans 主进程')
    info.write_text(text.replace('EchoSub 仍可','LiveTrans 仍可'),encoding='utf-8')
    group(REPO/'assets','assets','silero_vad_v6.onnx')
    group(RT/'sherpa_onnx/lib','models/speaker',SPEAKER_DLLS)
    group(RT/'onnxruntime/capi','runtime',VAD_DLLS)
    redist=Path('C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Redist/MSVC')
    crt=sorted(redist.glob('*/x64/Microsoft.VC*.CRT'))[-1]
    group(crt,'',DESKTOP_CRT)
    group(crt,'runtime/bin',WORKER_CRT)
    group(REPO/'licenses','licenses',NOTICES)
    put(REPO/'LICENSE','LICENSE.txt')
    put(REPO/'assets/fonts/LICENSE.txt','licenses/HarmonyOS-Sans.txt')
    put(RT/'onnxruntime/LICENSE','licenses/ONNX-Runtime.txt')
    put(RT/'onnxruntime/ThirdPartyNotices.txt','licenses/ONNX-ThirdPartyNotices.txt')
    put(next(RT.glob('sherpa_onnx-*.dist-info/licenses/LICENSE')),'licenses/sherpa-onnx.txt')
    marker=PKG/'runtime/portable.json'
    marker.write_text(json.dumps(dict(product='LiveTrans',version=RELEASE,architecture='windows-x64',defaultRuntime='auto',preferredBackend='vulkan',cpuRuntime='ct2-cpu',meeting=True),indent=2),encoding='utf8')
    profile=PKG/'data/config/v1.0.0/settings.json'
    profile.parent.mkdir(parents=True)
    profile.write_text(default_settings(),encoding='utf8')
    print('Staged dependencies',sum(f.stat().st_size for f in PKG.rglob('*') if f.is_file()),flush=True)
def binaries():
    put(REL/'livetrans-desktop.exe','LiveTrans.exe')
    group(REL,'runtime/bin',WORKERS)
def notices():
    (PKG/'使用说明.txt').write_text(f"""{TITLE}
Windows x64 离线便携版

1. 把整个 ZIP 解压到可写文件夹。建议留出至少 3 GB 可用空间。
2. 打开解压后的 {TITLE} 文件夹，双击 LiveTrans.exe。
3. 在“设置”中选择系统音频或系统麦克风，返回“实时字幕”点击“开始识别”。
4. 可在“设置”里点击 Base 或 Large 的名称或右侧圆圈切换模型，运行期间请先停止识别。
5. 启动应用或切换模型后自动加载所选模型。看到“当前使用 · 已加载”即可开始识别。预加载不会录音。

语音识别优先使用 Vulkan GPU，加载失败时自动使用 CT2 CPU。翻译仍在 CPU 上运行。
识别时，七点声纹右侧第一行显示运行状态，第二行显示实际设备和运行时间。
本版用于英语语音识别和英译简体中文。默认使用 Base，首次载入请等待模型准备完成。
Large v3 Turbo 对 CPU 和内存的要求更高。两个模型均已包含，正常使用无需联网、Python 或安装开发环境。
字幕会随上下文更新。纯 CPU 下使用 Large 时，Base 辅助生成预览，Large 负责定稿。对延迟敏感时建议使用 Base。
系统音频需要可用的播放设备。使用麦克风时请允许 Windows 桌面应用访问麦克风。

关闭主窗口默认最小化到系统托盘。点击托盘图标恢复主窗口，右键菜单可退出软件。
悬浮字幕默认随应用启动，不会自动录音。可在“设置”中开关悬浮字幕、设置样式、管理历史记录。
在设置中点击“字幕样式”调整外观，用下方的“悬浮字幕”开关控制显示。点击“清空历史记录”右侧的垃圾桶图标会立即删除全部历史记录，无法撤销。
背景透明度可选 0%、25%、75%、100%，默认为 75%。0% 时背景透明，100% 时背景不透明。
在“实时字幕”正文上向上滚动鼠标滚轮可回看字幕。向下滚回底部附近或点击“NEW”可恢复自动跟随。
悬浮字幕顶部可拖动，四边可调整大小，滚轮或拖动正文回看，移入右上角可关闭。
中英文共用选定字号。长句自动换行，空间不足时平滑向上滚动。回看后滚到底部可恢复自动跟随。

请保留文件夹结构。不要直接在压缩包预览窗口中运行 EXE。
data 保存本机设置和历史记录。翻译缓存保存在 models/opus-mt-en-zh 下。
这是可写的便携版，使用后请勿把自己的历史、设置和翻译缓存随文件夹转发。
原始 ZIP 只含干净的初始设置，没有任何用户历史、个人录音和翻译缓存。

模型清单
· Whisper Base 和 Large v3 Turbo 的 GGML FP16 权重供桌面选择，CT2 在内存中加载。
· 两个模型均为完整 FP16 权重，默认 CT2 CPU 会议模式无需额外的模型目录或量化文件。
· OPUS-MT 英译中、Silero VAD v6、CAM++ 说话人分析及本地运行库。
· Vulkan 加速使用 whisper.cpp 桥接库。CPU 模式无需 Vulkan 驱动。

Windows 文件版本和设置页显示 {RELEASE}。data/config/v1.0.0 是配置格式版本。
SHA256SUMS.txt 记录首次使用前各文件的 SHA-256 校验值。
""",encoding='utf-8-sig')
    folder=PKG/'licenses'
    reg=next((Path.home()/'.cargo/registry/src').glob('index.crates.io-*'))
    ct2=reg/'ct2rs-sys-0.12.0/CTranslate2'
    put(ct2/'LICENSE','licenses/CTranslate2-LICENSE.txt')
    for dep in ('ruy','cpu_features','spdlog'):
        for p in (ct2/'third_party'/dep).glob('LICENSE*'):
            if p.is_file():put(p,'licenses/'+dep+'-'+p.name+'.txt')
    entries=[TITLE+' · Windows x64','','CPUI / Rust · Windows · CTranslate2 · SentencePiece · SQLite',
        'HarmonyOS Sans SC © 2021 Huawei Device Co., Ltd. See HarmonyOS-Sans.txt.',
        'OpenAI Whisper / whisper.cpp (MIT) · https://huggingface.co/ggerganov/whisper.cpp',
        'OPUS-MT · https://huggingface.co/Helsinki-NLP/opus-mt-en-zh · models/opus-mt-en-zh/LICENSE',
        'CAM++ · 3D-Speaker / sherpa-onnx · models/speaker/LICENSE',
        'Silero VAD v6 · https://github.com/snakers4/silero-vad · Silero-VAD-LICENSE.txt',
        'ONNX Runtime · Microsoft · ONNX-Runtime.txt and ONNX-ThirdPartyNotices.txt',
        'Microsoft Visual C++ Redistributable x64 · application-local runtime components',
        '', 'Rust dependencies · Windows x64 runtime and build dependencies','']
    import subprocess
    tree=subprocess.check_output(['cargo','tree','--offline','--locked','--target','x86_64-pc-windows-msvc','--edges','normal,build','--prefix','none','--format','{p}','-p','livetrans-cpui-probe','-p','livetrans-translation','-p','livetrans-speaker','-p','livetrans-engine'],cwd=ROOT).decode('utf8','replace')
    active=set(tuple(line.split()[:2]) for line in tree.splitlines())
    with (folder/'Rust-third-party-licenses.txt').open('w',encoding='utf8') as out:
        for pkg in tomllib.loads((ROOT/'Cargo.lock').read_text(encoding='utf8'))['package']:
            name=pkg['name'];version=pkg['version']
            if (name,'v'+version) not in active or name.startswith('livetrans-'):continue
            d=reg/(name+'-'+version)
            if not (d/'Cargo.toml').exists(): d=ROOT/'vendor'/name
            if not (d/'Cargo.toml').exists():continue
            data=tomllib.loads((d/'Cargo.toml').read_text(encoding='utf8'))['package']
            line=f"{name} {version}   {data.get('license',data.get('license-file',''))}   {data.get('repository','')}"
            entries.append(line)
            out.write('\n\n================\n'+line+'\n')
            for src in sorted(d.iterdir()):
                if src.is_file() and src.name.upper().startswith(('LICENSE','COPYING','NOTICE','UNLICENSE')) and src.stat().st_size<500000:
                    out.write('\n'+src.name+'\n'+src.read_text(encoding='utf8',errors='replace')+'\n')
    (folder/'THIRD_PARTY_NOTICES.txt').write_text('\n'.join(entries)+'\n',encoding='utf-8-sig')
    print('Notices',len(entries))

def check_inventory():
    files=sorted(f for f in PKG.rglob('*') if f.is_file() and f!=PKG/'SHA256SUMS.txt')
    actual={f.relative_to(PKG).as_posix() for f in files}
    expected=release_files()
    if actual!=expected:
        raise ValueError(f'Missing: {sorted(expected-actual)}; unexpected: {sorted(actual-expected)}')
    for f in files:
        if f.is_symlink() or not f.stat().st_size:
            raise ValueError(f'Invalid release file: {f}')
    if (PKG/'data/config/v1.0.0/settings.json').read_text(encoding='utf8')!=default_settings():
        raise ValueError('Release settings must match the clean defaults')
    return files

def pack():
    if ZIP.exists():raise FileExistsError(ZIP)
    files=check_inventory()
    import subprocess
    version=subprocess.check_output([str(PKG/'LiveTrans.exe'),'--version'],creationflags=subprocess.CREATE_NO_WINDOW)
    if version.decode().strip()!=TITLE: raise ValueError('Release executable has the wrong version')
    manifest=PKG/'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{digest(f)}  {f.relative_to(PKG).as_posix()}\n' for f in files),encoding='utf8')
    archive=OUT/'packed.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for f in files+[manifest]:
            z.write(f,f.relative_to(OUT).as_posix())
    print('ZIP',archive,archive.stat().st_size,flush=True)
def extract():
    archive=OUT/'packed.zip'
    dest=OUT/'独立解压 验证'
    dest.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        allowed={TITLE+'/'+name for name in release_files() | {'SHA256SUMS.txt'}}
        if len(z.namelist())!=len(allowed) or set(z.namelist())!=allowed:
            raise ValueError('Archive does not match the release inventory')
        z.extractall(dest)
    unpack=dest/TITLE
    manifest=unpack/'SHA256SUMS.txt'
    assert manifest.read_bytes()==(PKG/'SHA256SUMS.txt').read_bytes()
    count=0
    for line in manifest.read_text(encoding='utf8').splitlines():
        expected,filename=line.split('  ',1)
        if digest(unpack/filename)!=expected:raise ValueError(filename)
        count+=1
    print('CRC and SHA-256 verified:',count,'files and manifest',flush=True)
def publish():
    archive=OUT/'packed.zip'
    if ZIP.exists():raise FileExistsError(ZIP)
    checksum=digest(archive)
    LOG.mkdir(parents=True,exist_ok=True)
    archive.rename(ZIP)
    (LOG/'zip-sha256.txt').write_text(f'{checksum}  {ZIP.name}\n',encoding='utf8')
    print(ZIP,ZIP.stat().st_size,checksum)
if __name__=='__main__':
    for command in sys.argv[1:]:
        {'stage':stage,'binaries':binaries,'pack':pack,'notices':notices,'extract':extract,'publish':publish}[command]()
