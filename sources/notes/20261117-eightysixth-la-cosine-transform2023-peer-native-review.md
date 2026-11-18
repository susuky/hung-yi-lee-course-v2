# 2023 DCT 流程：原尺寸圖面互審

狀態：passed。逐張檢查 32 張圖，12 張新增講義圖的圖說與 alt 全部吻合。初次兩張截斷輸出未計入，已各自重新單張開啟。

- assets/slides/la2023-la-2023-hw3/p12.png：p1/p2、兩個 example_data 和四個 example_output 檔名皆完整；圖說與配置相符。
- assets/slides/la2023-la-2023-hw3/p14.png：右方原始截圖第一列確為2；左側1000列規格與現存檔案1000值一致，caption已分清下載首值5。
- assets/slides/la2023-la-2023-hw3/p18.png：p1.py 兩個位置參數與三個固定 PNG 檔名均清楚，與圖說逐項一致。
- assets/slides/la2023-la-2023-hw3/p25.png：原頁紅字明寫 p2 呼叫 p1.gen_basis；兩個 TODO 函式名稱與各自輸入／輸出可讀，圖說正確。
- assets/slides/la2023-la-2023-hw3/p26.png：原頁允許閱讀與試改其他流程，繳交時保留原流程的條件明確；caption 與 alt 精確對應。
- assets/slides/la2023-la-2023-hw3/p29.png：評分頁明寫矩陣運算微誤差可能改變部分像素；2D DCT／逆轉換／重建圖各 1%，原圖文字完整。
- assets/slides/la2023-la-2023-hw3/p31.png：p1.py/p2.py、2023/11/17 23:59 GMT+8、每日 ×0.8 與格式 ×0.7、兩個 sys.argv 程式片段皆可讀；圖說保留歷史年份。
- assets/slides/la2023-la-2023-hw3/p33.png：FAQ 確實指定先取絕對值再找五個最大係數；caption 的保留原符號重建與既有計算相符。
- sources/code/la2023-cosine-transform/repository/example_data/test.png：512×512 灰階來源圖清楚，帽緣、羽飾、臉部與背景細節可供重建比較。
- sources/code/la2023-cosine-transform/repository/example_output/freq.png：官方 freq 參考圖 k 軸 0–1000、係數幅度及五個峰清楚，無裁切。
- sources/code/la2023-cosine-transform/repository/example_output/f1.png：官方 f1 參考圖振幅約 ±1，n 軸與 x_n 標記完整，週期波形可讀。
- sources/code/la2023-cosine-transform/repository/example_output/f3.png：官方 f3 參考圖比 f1 頻率高、振幅約 ±0.95；座標文字清楚，與第三個頻率分量一致。
- sources/code/la2023-cosine-transform/repository/example_output/signal.png：官方原信號圖首值約 5、其餘正負振盪與輸入資料相符；刻度與標籤完整。
- sources/code/la2023-cosine-transform/repository/example_output/reconstructed.png：官方重建灰階圖保留帽緣、羽飾與輪廓，局部平滑符合有損量化；無檔案損壞或顯示裁切。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-official-notebook-images/cell-19-output-02.png：官方 Notebook 留存的原圖輸出清楚，與資料夾測資呈現相同帽飾與背景狀態；來源紀錄保留為保存輸出。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-official-notebook-images/cell-19-output-04.png：保存重建圖清楚，caption 明示來源格 execution_count=null，與已全文讀取的官方 Notebook 狀態一致。
- assets/diagrams/cosine-transform-2023-workflow/freq.png：本次 freq 圖五峰、刻度與官方參考一致；80、134、204、560、711 已由獨立係數計算核實。
- assets/diagrams/cosine-transform-2023-workflow/f1.png：f1 實際輸出為索引 k=80 的單一分量，波形約 40 週期、振幅約 ±1；caption 敘述吻合數據。
- assets/diagrams/cosine-transform-2023-workflow/f3.png：f3 為選中五個頻率排序後的第三個 k=204；圖與獨立重建值一致，文字及座標未裁切。
- assets/diagrams/cosine-transform-2023-workflow/reconstructed.png：本次完整重建圖帽緣、羽飾與背景清楚，QF=70 與 8×8 分塊參數經數值覆核，所有像素可由獨立定義式重現。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-default-images/cell-011-01.png：預設 Notebook 頻譜完整顯示五個幅度峰與座標，對應 scale=1 的官方訊號。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-default-images/cell-011-02.png：預設 Notebook f1 索引 80 波形與主結果一致，振幅與 n 軸標記清楚。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-default-images/cell-011-03.png：預設 Notebook f3 保留索引 204，圖面與主結果一致、刻度完整。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-default-images/cell-013-01.png：16×16 小圖左上 8×8 區塊較亮，其餘灰階均勻，與常數分塊測資相符；正式 Notebook 另設顯示寬度 256。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-modified-images/cell-011-01.png：作者改參 scale=-2 頻譜幅度變兩倍、峰位置保持，圖例與座標清楚。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-modified-images/cell-011-02.png：作者改參 f1 振幅約 ±2、起點轉為負值，符合 scale=-2；字與軸均清楚。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-modified-images/cell-011-03.png：作者改參 f3 保持高頻，振幅約 ±1.9 且相位反轉，與負兩倍計算相符。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-modified-images/cell-013-01.png：作者改參小圖左上較亮區與其餘較暗區可辨，尺寸與保存重建像素一致；無額外標註裁切。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-peer-control-images/cell-011-01.png：同儕 scale=-0.5 圖的五峰幅度為原值一半，索引保持；坐標刻度清楚。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-peer-control-images/cell-011-02.png：同儕 f1 振幅約 ±0.5，起點為負、週期保持；符合實際 scale=-0.5 變參。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-peer-control-images/cell-011-03.png：同儕 f3 高頻波形振幅約 ±0.475，圖面與負半倍重建數值一致。
- sources/notes/20261117-eightysixth-la-cosine-transform2023-peer-control-images/cell-013-01.png：8×8 同儕重建圖呈接近白色的區塊，與 level=240、左上 3×3 加 30 後裁至 255 的保存像素一致；顯示 metadata 明定 width=256。
