from kube_jobs import submit_job


submit_job(
    job_name="prostate-gleason-export-virchow2-lin-probe",
    image="cerit.io/rationai/base:2.0.6",
    cpu=1,
    memory="4Gi",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://github.com/RationAI/prostate-gleason-grading.git workdir",
        "cd workdir",
        "uv sync",
        "uv run deployment/virchow2.py experiment/deployment=virchow2/linear_probe_mmci2k",
    ],
)
