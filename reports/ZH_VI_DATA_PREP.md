# Chuẩn bị dữ liệu zh→vi

## 1. Đảo chiều A/B

- A: **103,883** dòng → `A_train_zh_vi.parquet`
- B: **15,494** dòng → `B_train_zh_vi.parquet`

## 2. H1 sạch

| Bước | Dòng |
|---|---:|
| Raw | 394,662 |
| Sau drop_duplicates | 57,877 |
| Sau lọc len ≥10 | 39,423 |
| Bỏ sản phẩm trùng eval | -461 (149 sản phẩm) |
| **Còn lại** | **38,962** |

- Unique products: 14,638
- Unique pairs: 38,962
- Token xấp xỉ: 3.860M

## 3. Master

- Tổng dòng: **142,845**
- Bỏ trùng cross-set: 0
- Phân bố nguồn: `{'A': 103883, 'H1': 38962}`
- Token xấp xỉ: **8.148M**

| Độ dài | min | p25 | median | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| source chars | 1 | 7 | 15 | 31 | 170 | 5115 |
| target chars | 1 | 14 | 36 | 88 | 380 | 13834 |

Phân bố group:

```json
{
  "1688_attribute": 66501,
  "1688_description": 38962,
  "1688_title": 14540,
  "tiki_attribute": 12486,
  "tiki_title": 10356
}
```
