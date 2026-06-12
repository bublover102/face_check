# PC 摄像头人脸监控 APP

这是一个本地桌面监控 APP：用 PC 摄像头检测人脸，录入本人后开启监控；识别为本人时不动作，识别为陌生人时显示“你是谁”，陌生人连续停留 5 秒后开始录像，并保存到本地目录。

## 运行

先安装依赖：

```powershell
& 'C:\Users\38900\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m pip install -r requirements.txt
```

然后启动：

```powershell
.\run.bat
```

## 使用

1. 点击“录入我的人脸”，正对摄像头等待采集完成。
2. 点击“开启监控”。
3. 如出现陌生人，画面显示“你是谁”；连续停留 5 秒后自动录像。
4. 录像默认保存到 `recordings`，可在 APP 内切换目录。

## 说明

- 本项目使用 OpenCV Haar 模型进行本地人脸检测，不会上传摄像头画面。
- “识别阈值”越小越严格，越大越宽松。第一次使用建议在稳定光线下录入。
- 这是轻量本地识别方案，适合个人电脑近距离监控；不是门禁级生物识别系统。
