# workers

这个文件夹里的脚本由主程序通过不同 runtime 的 Python 调用。

例如：

```text
runtime/cpu/python.exe workers/infer_worker.py ...
runtime/directml/python.exe workers/infer_worker.py ...
runtime/nvidia/python.exe workers/infer_worker.py ...
runtime/openvino/python.exe workers/infer_worker.py ...
```

这样每个运行环境的 onnxruntime 包互不冲突。
