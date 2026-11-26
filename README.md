# 造纸质检：黑斑掩膜与上下文分块预算

一个 Flask + NumPy 的造纸质检小应用。上传灰度巡检图并填写模型单次可接收的图块像素上限后，页面会输出：

- 纸面黑斑掩膜、红色叠加图和灰度原图；
- 实际最大输入块的高宽与像素数（包含分块周边所需上下文）；
- 递归分块方案及每块的输出矩形、输入矩形；
- 分块结果与整图 NumPy 推理是否逐像素相同；
- 预算不足以容纳任一输出像素的最小原图矩形时，只返回失败原因，不生成掩膜。

## 固定模型

输入为灰度图 `gray`（0=黑，255=白）。为了让“暗”成为正向信号，并让卷积的零填充表示“无暗度/纸面白”，先做固定预处理：

```text
darkness = 1 - gray / 255
```

然后执行：

```text
3×3 Conv, stride=2, zero-pad=1, 固定权重 -> ReLU
Nearest upsample ×2 -> 取左上角裁回 H×W
3×3 Conv, stride=1, zero-pad=1, 固定权重
mask = final_logit > 0
```

权重直接写在 `paper_qc/core.py`：第一层是局部平均暗度减固定纸面阈值，第二层是正的 3×3 邻域累加。它们是确定性的启发式权重，不依赖网络或训练文件。

## 上下文与分块预算

对于输出行区间 `[r0, r1)`，第二层卷积会访问最近邻放大图的行：

```text
max(0, r0 - 1) ... min(H - 1, r1)
```

这些放大图坐标 `u` 对应第一层特征行 `u // 2`。第一层特征行 `i` 又依赖原图行 `2i-1 ... 2i+1`。列方向同理，因此可以得到每个输出块对应的**最小原图矩形**。

- 较大图片内部的单个输出像素最多需要 `5×5=25` 个原图像素；
- 边界和小图会自动裁到图像范围内；
- 奇数高宽、奇数起点通过全局 stride-2 相位计算，不需要额外补一行/列来对齐；
- 规划器从整图开始，只要输入矩形像素数超过预算，就沿较长上下文轴递归二分，直到每块都不超过预算；
- 如果单个输出像素的最大最小矩形都超过预算，则返回 `BudgetError`。

分块推理使用坐标感知的批量 NumPy 计算，保持与整图实现相同的权重、卷积核遍历顺序和累加顺序。测试使用 `np.array_equal` 校验布尔掩膜逐像素一致。

## Docker Compose 启动

```bash
docker compose up --build
```

打开：<http://localhost:5000>

Compose 会构建镜像、用 Gunicorn 启动 `app:app`，并映射到宿主机 `5000` 端口。健康检查地址为 `/health`。

也可以直接使用内置样图：打开页面后点击 **“用跨块样图试跑”**。

## 本地运行

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

然后访问 <http://127.0.0.1:5000>。

## HTTP API

### `GET /health`

返回：

```json
{"status": "ok"}
```

### `GET /sample.png`

返回内置的 `65×49` 奇数尺寸样图。

### `POST /api/analyze`

`multipart/form-data` 参数：

- `image`：图片文件；
- `pixel_budget`：单块像素上限；
- `use_sample=1`：使用内置样图，可不上传文件。

成功响应包含 `width`、`height`、`budget`、`tile_count`、`max_input_block`、`max_input_pixels`、`minimum_required_shape`、`exact_match`、分块预览和 PNG 的 Base64。

预算不足时返回 HTTP `422`：

```json
{
  "ok": false,
  "error": "预算不足：每个输出像素所需的最小原图上下文最大为 5×5=25 像素，而当前上限只有 24 像素。",
  "required_pixels": 25,
  "required_shape": [5, 5]
}
```

表单路由为 `POST /analyze`（`POST /` 也可），返回服务端渲染页面。

## 跨块样图

样图路径：`sample/black_spot_cross_tile.png`

![黑斑跨块样图](sample/black_spot_cross_tile.png)

- 尺寸：`65×49`，宽高均为奇数；
- 生成脚本：`python scripts/create_sample.py`；
- 推荐预算：`1024`；
- 递归规划结果：4 个输出块，分界为列 32、行 24；
- 黑斑中心位于分界交点，掩膜在四个块中都有检出像素；
- 实测最大输入块：`28×36=1008` 像素，未超过 `1024`；
- `exact_match=true`。

预算 `24` 会失败；预算 `25` 可以交付完整掩膜。

## 测试

```bash
pip install -r requirements-dev.txt
pytest -q
```

交付前实测：

```text
301 passed
```

测试覆盖 `1×1` 到 `16×16` 的全部小尺寸、多种奇数/偶数和长条尺寸、多档预算、预算失败、Flask 表单、JSON API、样图和上传流程。

## 已知限制 / 后续可做

- 当前交付环境没有安装 Docker CLI/守护进程，因此这里实际运行了测试、Flask 开发服务器和 Gunicorn 入口，但没有真实执行 `docker compose build/up`；Compose YAML 已做解析校验。
- 权重是固定透明启发式权重，未使用真实造纸数据集训练或评估漏检率/误检率。
- 当大图配合 `25` 像素极限预算时，数学上会产生接近“每输出像素一块”的大量块；执行已做向量化批处理，API/页面只预览前 100 块，但核心层仍保留完整块对象。若要支持数千万像素图片，可进一步改成流式紧凑规划器。
- 最近邻放大后的奇数尺寸裁剪采用常见的左上角裁剪（`up[:H, :W]`）；若业务参考实现要求居中裁剪，需要同步修改整图和坐标映射。
