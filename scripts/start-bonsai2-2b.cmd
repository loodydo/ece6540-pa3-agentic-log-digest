@echo off
rem Bonsai 2 2B (PQ2_0) on the GPU with PrismML's llama.cpp fork (stock llama.cpp cannot load this file).
rem Server defaults are the values PrismML's model card gives for thinking mode:
rem   temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.0, repetition penalty 1.0.
rem Context 16384 tokens, all layers on the GPU, one slot. API base: http://127.0.0.1:8080/v1
rem --cache-ram 0: no host-memory prompt cache. The default (8 GiB per server) filled this laptop's
rem   memory when three servers ran together, and every pipeline request is a new window anyway.
rem llama.cpp and the models are expected under %USERPROFILE%\llm (set LLM_HOME to use another folder).
rem Extra llama-server options can be appended, e.g.  start-bonsai2-2b.cmd --port 8081
setlocal
if "%LLM_HOME%"=="" set "LLM_HOME=%USERPROFILE%\llm"
"%LLM_HOME%\bin\bonsai\llama-server.exe" -m "%LLM_HOME%\models\Ternary-Bonsai-2-2B-PQ2_0.gguf" --alias bonsai-2-2b -ngl 99 -np 1 -c 16384 --no-mmap --cache-ram 0 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.0 --repeat-penalty 1.0 --host 127.0.0.1 --port 8080 %*
