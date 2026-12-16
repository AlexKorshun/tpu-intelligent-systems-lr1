# Паспорт локального сервера
17 декабря 2026 г., Томск. Windows x64, Intel Core i7-12700H, 32 ГиБ DDR4-3200, 8 потоков для генерации и обработки входа, CPU без выгрузки слоёв на GPU. Сервер llama.cpp b13385 (1.2.0-dev, 451ada150), сборка Windows CPU x64. OpenAI API на http://127.0.0.1:8080/v1, настройки в endpoint.yaml. Для обычного использования выберите один слот с кешированием, чтобы сохранить доступ ко всему контексту. Для последующих работ генерация может завершаться по EOS. В опытах задан ignore_eos=true.

**Модель** Qwen/Qwen3-4B-Instruct-2507, GGUF Q4_K_M от bartowski, 2 497 280 736 байт. Ревизия конвертации ae44f08e1392f39c0e474af10c3ff8355c8b6688. Загружать из корня проекта в чистом клоне.

~~~powershell
curl.exe -fL https://github.com/ggml-org/llama.cpp/releases/download/b13385/llama-b13385-bin-win-cpu-x64.zip -o bin.zip
if ((Get-FileHash bin.zip).Hash -ne '151375d72b371fdc4b8eb3c888eae307a38db0a0e37b75c33dfb552edd80ff59') { throw 'Server SHA-256' }
Expand-Archive bin.zip bin
curl.exe -fL https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/resolve/ae44f08e1392f39c0e474af10c3ff8355c8b6688/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -o weights.gguf
if ((Get-FileHash weights.gguf).Hash -ne '2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e') { throw 'Model SHA-256' }
~~~

## Команды запуска по одной
В порядке check/input/output, cache, load, half. При автоматическом эксперименте run.py выполняет их сам.

~~~powershell
bin/llama-server.exe -m weights.gguf -a Qwen3-4B-Instruct-2507 -ngl 0 -c 16384 -np 1 -t 8 -tb 8 --no-kv-unified --jinja --no-cache-prompt --host 127.0.0.1 --port 8080
bin/llama-server.exe -m weights.gguf -a Qwen3-4B-Instruct-2507 -ngl 0 -c 16384 -np 1 -t 8 -tb 8 --no-kv-unified --jinja --cache-prompt --host 127.0.0.1 --port 8080
bin/llama-server.exe -m weights.gguf -a Qwen3-4B-Instruct-2507 -ngl 0 -c 16384 -np 4 -t 8 -tb 8 --no-kv-unified --jinja --no-cache-prompt --host 127.0.0.1 --port 8080
bin/llama-server.exe -m weights.gguf -a Qwen3-4B-Instruct-2507 -ngl 0 -c 8192 -np 4 -t 8 -tb 8 --no-kv-unified --jinja --no-cache-prompt --host 127.0.0.1 --port 8080
~~~

| Серии | Слоты × позиции | K, МиБ | V, МиБ | Всего, МиБ |
|---|---:|---:|---:|---:|
| check, input, output, cache | 1 × 16384 | 1152 | 1152 | 2304 |
| load | 4 × 4096 | 1152 | 1152 | 2304 |
| half | 4 × 2048 | 576 | 576 | 1152 |

Журналы фактических запросов находятся в runs в файлах server.log. Отдельные диагностические запуски в logs добавляют только -lv 4. Строки n_layer, n_head_kv, n_embd_head_k и llama_kv_cache подтверждают 36 слоёв, 8 KV-голов, размерность 128 и FP16. Один токен требует 144 КиБ. В режиме раздельного KV число cells в строке кеша указано на слот. Модель и сервер поддерживают шаблон Jinja, вызовы инструментов в этих опытах не проверялись.
