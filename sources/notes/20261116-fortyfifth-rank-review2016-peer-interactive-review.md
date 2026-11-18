# 旋轉與投影互動頁：程式與數學互審

狀態：passed。完整 HTML／CSS／JavaScript 已閱讀，實際 inline JavaScript 與事件處理函式的 35 個測例全部通過。測例在 functions 的 V8 執行環境中使用最小 DOM 物件；真瀏覽器版面與鍵盤操作由 root 接續。

## 修正

原本使用 ((deg % 360) + 360) % 360。加上 360 的那一步會把部分可表示的近直角值捨入成精確直角，進而顯示零矩陣與 rank 0。現在直接使用帶正負號的 deg % 360，對正負的精確直角分支個別判定，其餘角度計算 sin/cos。

| 角度 | 修前 cos θ | 修後 cos θ | 修後 rank |
|---|---:|---:|---:|
| 89.99999999999999 | 0 | 2.832769449e-16 | 1 |
| 90.00000000000001 | 0 | -3.828568699e-16 | 1 |
| 269.99999999999994 | 0 | -1.071875440e-15 | 1 |
| 270.00000000000006 | 0 | 7.044813998e-16 | 1 |
| -89.99999999999999 | 0 | 2.832769449e-16 | 1 |
| -90.00000000000001 | 0 | -3.828568699e-16 | 1 |

精確 90°／270° 的 cos 仍為 0，rank 為 0。3–4–5 預設旋轉維持 RPv=(0.6,0.8)、PRPv=(0.6,0)。修正程序 574dbc2430434961b947af5b13bb38bf 已觀察 exit code 0。

## 已核對的關係

P=diag(1,0)，先投影得到 (x,0)，旋轉得到 (x cosθ,x sinθ)，再投影得到 (x cosθ,0)。矩陣 PRP=diag(cosθ,0)，秩由 cosθ 是否為零決定。x=y=0 時所有輸出向量都是零，預設旋轉的矩陣秩仍為 1；x=0,y=2 也符合這個結果。

圖面採兩圖共用範圍，範圍包含輸入與旋轉後的座標。小非零數以科學記號顯示。preset、角度與向量 input、slider、submit、reset 和空欄位訊息均已執行核對。

## 真瀏覽器操作測例

| 操作 | 預期結果 |
|---|---|
| reset | x=1,y=2,angle=53.13010235415598; Pv=(1,0), RPv=(.6,.8), PRPv=(.6,0), rank1 |
| 90° then270° presets | RPv=(0,1)/(0,-1), PRPv=(0,0), rank0 |
| angle89.999/90.001 and269.999/270.001 | rank1, nonzero small c displayed in scientific notation |
| angle90.00000000000001 | rank1, preserve nonzero c |
| x=0,y=0,3-4-5 | all zero vectors, rank1, origin marker visible |
| x=0,y=2,3-4-5 | original vertical vector, zero projections and RPv, rank1 |
| x=-3,y=4,90° | Pv=(-3,0), RPv=(0,-3), PRPv=(0,0), rank0; all endpoints visible |
| manual-90,manual450,range180 | wrapped equivalent rotation; slider/input synchronization; range180 outputs(-x,0) |
| clear one number thenreset | message then complete default recovery |
| keyboard Tab/arrow/Enter at desktop and375px | focus visible, slider responds, form prevents navigation, all buttons/results reachable |
