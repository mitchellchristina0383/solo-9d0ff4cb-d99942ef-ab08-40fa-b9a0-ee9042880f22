# 板材缺陷检测 · 样本确定性复取 API

训练员遇到异常样本时，按 **轮号 + 样本号** 复取当时送进模型的裁剪图和缺陷框。
裁剪位置、框坐标和图像字节在**换序、换批、并发、重启**后都保持一致。

- FastAPI + Pillow，`/docs` 直接演示
- 内置 12 张带框样图（`samples/`，合成板材缺陷：划痕/污渍/凹坑/裂纹）
- SQLite 保存样图目录、轮次、开轮时的标注快照和更正幂等日志
- Docker Compose 一条命令启动

## 快速启动

```bash
docker compose up --build -d
open http://localhost:8000/docs          # 交互式演示
curl -s http://localhost:8000/health
```

数据持久化在具名卷 `plate-data`（SQLite + 裁剪图缓存），`docker compose down`
不会丢数据；`docker compose down -v` 才会清空。

本地不带 Docker 运行：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 数据模型与一致性规则

| 概念 | 说明 |
| --- | --- |
| 样图目录 | `samples/manifest.json` 在启动时幂等导入 SQLite；样图文件内容变化时才重新播种标注，训练员的更正不会被重启覆盖 |
| 开轮 | `POST /rounds` 固定 `seed`、`crop_width`、`crop_height`，并把**当时整套标注**复制进 `round_annotations` |
| 裁剪原点 | 只由 `sha256("plate-crop-v1:{seed}:{sample_no}")` 决定，与批次、顺序、线程、进程无关；不含任何可变 RNG 状态 |
| 取图 | 永远读该轮的 `round_annotations` 快照，绝不读实时目录。旧轮次首次取某个样本也照用开轮标注 |
| 框换算 | 先裁到图内，再减去裁剪原点；完全在图外的框丢弃并计入 `dropped_outside`；部分可见的框标 `clipped=true` 并附 `source_box` |
| 图像字节 | 渲染结果按 `(样图 sha256, 裁剪矩形)` 缓存到磁盘，先写临时文件再原子改名；同一请求并发时字节完全一致 |
| 更正 | `POST /corrections` 一次提交多张样本；**任一框越界/退化/标签为空则整批回滚**；`expected_rev` 做乐观锁；`correction_id` 幂等重放 |

已开轮次的快照**不会**被更正改动——这是有意的：同一轮训练期间数据必须稳定。
更正只影响实时目录和此后新开的轮次。需要一轮内用新标注，请开新轮。

### 轮次快照与更正的关系（实测）

```
POST /rounds {"name":"old", seed:42, crop:[320,240]}
GET  /rounds/old/samples/6        -> 快照 A
POST /corrections                 -> 目录改为标注 B，revision 0 -> 1
GET  /rounds/old/samples/6        -> 仍是快照 A（字节和框都不变）
POST /rounds {"name":"new", ...}  -> 快照 B
GET  /rounds/new/samples/6        -> 标注 B
```

## API 一览

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 健康检查（样图数、轮次数、当前标注修订号） |
| GET | `/revision` | 当前标注修订号，更正时作为 `expected_rev` |
| GET | `/samples` | 内置样图目录（含 sha256） |
| GET | `/samples/{n}` | 单张样图 + **实时**标注 |
| GET | `/samples/{n}/image` | 原始内置样图 PNG |
| POST | `/rounds` | 开轮，快照整套标注 |
| GET | `/rounds` / `/rounds/{r}` | 轮次列表 / 详情 |
| GET | `/rounds/{r}/snapshot` | 该轮冻结的整套标注 |
| GET | `/rounds/{r}/samples/{n}` | **确定性复取**：裁剪矩形、base64 可选、框、图像 sha256 |
| POST | `/rounds/{r}/batch` | 批量取图，`{"sample_nos":[5,2,2,9]}`；自动去重、按样本号排序 |
| GET | `/rounds/{r}/samples/{n}/image` | 裁剪图 PNG（哈希与 JSON 一致） |
| GET | `/rounds/{r}/samples/{n}/preview` | 带框预览 PNG，`/docs` 里可直接看 |
| POST | `/corrections` | 成批更正标注，失败整批退回 |

错误统一为 `{"code","message","details"}`，例如：
`round_not_found` / `sample_not_found` / `invalid_crop` / `round_exists` /
`revision_mismatch` / `invalid_annotation` / `correction_id_reused`。

## 在 /docs 里演示（3 步）

1. `POST /rounds`

   ```json
   {"name": "demo-01", "seed": 20241203, "crop_width": 320, "crop_height": 240}
   ```

2. `GET /rounds/demo-01/samples/5` —— 记下 `crop.x/y`、`image_sha256`、框。
   再请求一次、或换 `POST /rounds/demo-01/batch {"sample_nos":[5,1,5,9]}`，
   样本 5 的三项值完全相同。

3. 浏览器打开 `/rounds/demo-01/samples/5/preview` 看裁剪图和框；
   `/rounds/demo-01/samples/5/image` 得到纯裁剪图。

更正示例（一次两张样本；最后一张的框故意越界会整批退回）：

```json
{
  "correction_id": "fix-20241203-a",
  "expected_rev": 0,
  "updates": [
    {"sample_no": 5, "boxes": [{"label": "scratch", "x1": 20, "y1": 30, "x2": 180, "y2": 90}]},
    {"sample_no": 6, "boxes": [{"label": "pit", "x1": 40, "y1": 40, "x2": 100, "y2": 100}]}
  ]
}
```

把任一 `x2` 改成 `961`（超过 960 宽）会返回 `422 invalid_annotation`，
两张样本都保持原样，`/revision` 也不变。

## 自测

```bash
pip install pytest httpx
python -m pytest tests -q          # 21 项，含并发与重启
python scripts/selfcheck.py http://localhost:8000   # 对运行中的服务做端到端核对
python scripts/generate_samples.py                  # 重新生成内置样图（可重复、字节一致）
```

## 本次实测结果

| 项目 | 结果 |
| --- | --- |
| 单元/集成测试（`pytest`，pinned 依赖 fastapi 0.115.6 / Pillow 11.1.0 / pydantic 2.10.4） | **21 passed** |
| 实时服务自检 `scripts/selfcheck.py`（uvicorn + 真实 HTTP） | **17 项全 PASS** |
| 32 个并发、各自乱序/重复的批量请求 vs 单张基线 | 全部逐字节 + 逐框一致 |
| 反转顺序 + 重复样本号的批取 | 一致 |
| 杀掉进程、清空渲染缓存、重启后复取 12 张 | 全部一致（缓存重新生成 12 个文件） |
| 越界框成批更正 | `422`，整批回滚，`/revision` 不变，另一张样本未被改动 |
| 过期 `expected_rev` 更正 | `409 revision_mismatch`，数据不变 |
| 同一 `correction_id` 重放 | 返回原结果，`replayed=true`，修订号不再 +1 |
| 开轮后更正，再取旧轮 | 旧轮快照字节/框不变；新轮拿到新标注 |
| `/docs`、`/openapi.json` | `200` |

## 已知余项 / 边界

- **未在本机跑 Docker**：环境里没有 docker/docker compose，镜像是按 pinned
  依赖验证的；`docker compose up --build` 未实际执行，需在有 Docker 的机器上确认一次。
- **单 uvicorn 进程**：SQLite 已开 WAL + `BEGIN IMMEDIATE`，渲染缓存用原子改名，
  理论上多 worker 也安全，但默认只开 1 个进程，未做多 worker 压测。
- **更正不回填旧轮**：有意为之（训练期数据稳定）。若要“热修”，需要显式开新轮。
- **坐标是半开区间像素框** `[x1,x2) × [y1,y2)`，`x2/y2` 为开区间上界；
  若对接要求包含式坐标，需要在客户端做 `+1` 转换。
- **样图是合成图**：`scripts/generate_samples.py` 生成，不是真实产线图；
  替换真实数据时保持 `samples/manifest.json` 的同名字段即可。
- 裁剪尺寸上限 4096、批上限 256、单批更正 64 张样本，都是保守常量，可按需调大。
