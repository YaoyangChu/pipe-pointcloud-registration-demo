# 空间管道点云对接 3D 可视化仿真 Demo（PCA + ICP）

基于 `Open3D` + `NumPy` + `Plotly` 的管道点云配准（粗对准 PCA + 精对准 ICP）交互式 3D 演示项目。

## 文件说明
- `pipe_pca_icp_demo.py`：生成带 90° 弯头与法兰端面的模拟空间管道点云，完成 PCA 粗对准（含 4 方向消歧）与 Point-to-Point / Point-to-Plane ICP 精对准，并导出交互式 3D 网页。
- `pipe_registration_3d.html`：离线单文件 3D 可视化交互页面，双击即可在浏览器中查看各阶段对准效果与精度指标。

## 本地运行
```bash
python3 -m venv .venv
.venv/bin/pip install numpy open3d
.venv/bin/python pipe_pca_icp_demo.py --no-gui   # 仅更新 3D HTML 网页
.venv/bin/python pipe_pca_icp_demo.py            # 弹出 Open3D 原生 3D 窗口并更新 HTML
```
