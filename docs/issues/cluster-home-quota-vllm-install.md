# Installing vLLM filled the cluster home-directory quota

**Found:** 2026-10-09, while setting up L7. **Severity:** operational (fixed within minutes).

`conda create -n vllm` plus `pip install vllm` wrote the env (6.5 GB) and pip's cache
(6.9 GB) into `$HOME`, which has a 20 GB quota on the cluster. The install failed with
`OSError: [Errno 122] Disk quota exceeded`, and a full home directory can break other
jobs that write logs there. Both directories were deleted at once (home back to 7 GB of
20 GB).

**Fix:** an existing vLLM 0.31.0 env already lives in project storage
(`$STORE/envs/vllm`). The L7 job activates it read-only and finds NFL Football Fine-Tuning
via `PYTHONPATH` instead of `pip install`-ing into it. Lesson: on the cluster, conda envs and
pip caches belong in project storage (1 TB), never `$HOME`.
