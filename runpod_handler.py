# runpod_handler.py
import os
import re
import sys
from argparse import Namespace
from pathlib import Path

import requests
import runpod
import torch

# Adiciona o diretório do script de separação ao path do Python
PROJECT_DIR = Path(__file__).resolve().parent
UVR_DIR = PROJECT_DIR / 'ultimatevocalremovergui-master'
sys.path.insert(0, str(UVR_DIR))
os.chdir(UVR_DIR)
from run_separation import execute_separation

# --- LÓGICA DE DOWNLOAD DE MODELOS ---
BASE_MODEL_URL = "https://github.com/AudioFB/smets-backend/releases/download/v1.0.0-models/"

# Mapeamento de nomes de modelos para seus arquivos e destinos
MODEL_FILES = {
    "htdemucs": {
        "files": ["htdemucs.yaml", "955717e8-8726e21a.th"],
        "dest": "models/Demucs_Models/v3_v4_repo"
    },
    "htdemucs_6s": {
        "files": ["htdemucs_6s.yaml", "5c90dfd2-34c22ccb.th"],
        "dest": "models/Demucs_Models/v3_v4_repo"
    },
    "Reverb_HQ_By_FoxJoy": {
        "files": ["Reverb_HQ_By_FoxJoy.onnx"],
        "dest": "models/MDX_Net_Models"
    }
}

# Job ID seguro para usar em /tmp/<jobId> e no nome do zip no R2.
# Aceita letras, números, ponto, hífen e underscore (ex.: "6b19965089392-Arthur.wav"
# do CHECKMY.MUSIC). Precisa começar com letra/número e não pode conter "..".
JOB_ID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,199}')


def is_safe_job_id(job_id):
    return bool(JOB_ID_RE.fullmatch(job_id)) and '..' not in job_id


def notify_failure(job_input, message):
    """
    Avisa o backend do cliente (finish_job.php) que o job falhou, para o front
    parar de esperar. É best-effort: se o cliente não mandou baseUrl ou o
    endpoint não existir, apenas registra no log e segue.
    """
    base_url = str(job_input.get('baseUrl') or '').rstrip('/')
    job_id = str(job_input.get('jobId') or '')
    if not base_url or not job_id:
        return
    finish_url = f"{base_url}/mixbuster/finish_job.php"
    payload = {
        'jobId': job_id,
        'error': message,
        'originalFilename': str(job_input.get('originalFilename') or ''),
    }
    try:
        requests.post(finish_url, data=payload,
                      headers={'User-Agent': 'Mozilla/5.0'}, timeout=(10, 20))
        print(f"Falha notificada em {finish_url}")
    except requests.exceptions.RequestException as exc:
        print(f"AVISO: não foi possível notificar a falha em {finish_url}: {exc}")


def fail(job_input, message):
    """Registra o erro no log, avisa o cliente e devolve o erro ao RunPod."""
    print(f"ERRO: {message}")
    notify_failure(job_input, message)
    return {'error': message}


def download_model_if_needed(model_name):
    """
    Verifica se os arquivos de um modelo existem localmente.
    Se não existirem, faz o download deles.
    """
    if model_name not in MODEL_FILES:
        print(f"Aviso: Modelo '{model_name}' não está mapeado para download.")
        return

    model_info = MODEL_FILES[model_name]
    dest_path = Path(model_info["dest"])
    dest_path.mkdir(parents=True, exist_ok=True)  # Cria o diretório de destino se não existir

    for filename in model_info["files"]:
        file_path = dest_path / filename
        if file_path.exists():
            print(f"Modelo '{filename}' já existe localmente. Pulando download.")
            continue

        url = BASE_MODEL_URL + filename
        print(f"Baixando modelo '{filename}' de {url}...")
        try:
            response = requests.get(url, stream=True, timeout=(15, 180))
            response.raise_for_status()
            partial_path = file_path.with_suffix(file_path.suffix + '.part')
            with open(partial_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            partial_path.replace(file_path)
            print(f"Download de '{filename}' concluído.")
        except requests.exceptions.RequestException as e:
            # Se o download falhar, o job deve parar.
            raise RuntimeError(f"Falha ao baixar o modelo '{filename}': {e}") from e


def handler(job):
    # Bloco de verificação da GPU...
    print("--- VERIFICAÇÃO DE AMBIENTE SERVERLESS ---")
    is_cuda_available = torch.cuda.is_available()
    print(f"CUDA está disponível? {is_cuda_available}")
    if is_cuda_available:
        print(f"Nome da GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("AVISO CRÍTICO: GPU não encontrada.")
    print("-----------------------------------------")

    job_input = job.get('input') or {}

    job_id = str(job_input.get('jobId', ''))
    print(f"Job recebido: jobId={job_id!r}, model={job_input.get('model_name')!r}")
    if not is_safe_job_id(job_id):
        # Sem callback aqui: um jobId inválido não identifica uma pasta no cliente.
        print(f"ERRO: Job ID inválido: {job_id!r}")
        return {'error': f'Job ID inválido: {job_id!r}'}

    try:
        args = Namespace(
            jobId=job_id,
            audioUrl=job_input['audioUrl'],
            filename=os.path.basename(str(job_input['originalFilename']).replace('\\', '/')),
            model_name=job_input['model_name'],
            process_method=job_input['process_method'],
            baseUrl=job_input['baseUrl'],
            isRunPod="True"
        )
    except KeyError as e:
        return fail(job_input, f"Parâmetro obrigatório ausente no input: {e}")

    if args.filename in ('', '.', '..'):
        return fail(job_input, f"Nome de arquivo inválido: {job_input.get('originalFilename')!r}")

    # --- ETAPA DE OTIMIZAÇÃO: BAIXAR APENAS O MODELO NECESSÁRIO ---
    try:
        download_model_if_needed(args.model_name)
    except RuntimeError as e:
        return fail(job_input, str(e))

    work_dir = f"/tmp/{args.jobId}"
    os.makedirs(work_dir, exist_ok=True)
    input_path = os.path.join(work_dir, args.filename)

    try:
        print(f"Baixando arquivo de áudio de: {args.audioUrl}")
        response = requests.get(args.audioUrl, headers={'User-Agent': 'Mozilla/5.0'}, stream=True, timeout=(15, 180))
        response.raise_for_status()
        with open(input_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download do áudio concluído.")
    except requests.exceptions.RequestException as e:
        return fail(job_input, f"Falha ao baixar o arquivo do Cloudflare R2: {e}")

    try:
        result = execute_separation(args)
    except Exception as e:  # erro inesperado na separação (ex.: GPU sem memória)
        return fail(job_input, f"Erro inesperado na separação: {e}")

    if result.get("error"):
        return fail(job_input, result["error"])

    print("Handler concluído com sucesso.")
    return {**result, "jobId": args.jobId}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
