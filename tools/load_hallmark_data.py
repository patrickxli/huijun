from pathlib import Path
import urllib.request

DATA_DIR = Path("data/msigdb")  # 替换为你实际的数据目录
gmt_path = DATA_DIR / "h.all.v2026.2.Hs.symbols.gmt"

if not gmt_path.exists():
    gmt_path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/"
        "2026.2.Hs/h.all.v2026.2.Hs.symbols.gmt"
    )
    urllib.request.urlretrieve(url, gmt_path)

print(gmt_path, gmt_path.stat().st_size)
