"""Rebuild the five-page A4 report from saved experiment results and figures."""
from pathlib import Path
import argparse, json
from html import escape
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent

def build(font=None):
    font = Path(font) if font else Path("C:/Windows/Fonts/msjh.ttc")
    if not font.exists():
        raise FileNotFoundError("Pass --font with a Traditional Chinese TrueType font.")
    pdfmetrics.registerFont(TTFont("A4Chinese", str(font), subfontIndex=0))
    bold = font.with_name("msjhbd.ttc")
    if bold.exists():
        pdfmetrics.registerFont(TTFont("A4ChineseBold", str(bold), subfontIndex=0))
    else:
        pdfmetrics.registerFont(TTFont("A4ChineseBold", str(font), subfontIndex=0))
    body = ParagraphStyle("body", fontName="A4Chinese", fontSize=10, leading=16,
                          textColor=colors.HexColor("#243747"), wordWrap="CJK")
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=13)
    heading = ParagraphStyle("heading", parent=body, fontName="A4ChineseBold", fontSize=12, leading=18)
    result = json.loads((ROOT/"outputs/results.json").read_text(encoding="utf-8"))
    historical = json.loads((ROOT/"reference_outputs/results.json").read_text(encoding="utf-8"))
    path = ROOT/"report.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("2017 Fall A4 - Matching-aware conditional GAN")
    c.setAuthor("李弘毅課程學習講義")
    measurements = []
    def page(number,title,wide=False):
        size = landscape(A4) if wide else A4
        c.setPageSize(size)
        w,h=size
        c.setFillColor(colors.HexColor("#275d7b"));c.rect(0,h-11,w,11,fill=1,stroke=0)
        c.setFont("A4Chinese",9);c.setFillColor(colors.HexColor("#5c7281"))
        c.drawString(42,h-35,"2017 秋季 A4 / 原始資料與實際訓練")
        c.setFont("A4ChineseBold",18);c.setFillColor(colors.HexColor("#142f45"))
        c.drawString(42,h-66,title)
        c.setFont("A4Chinese",8)
        c.drawString(42,22,"原題 2017 / 本篇重現 2026 / 完整輸出與程式附於實驗包")
        c.drawRightString(w-42,22,str(number)+" / 5")
        return w,h,h-88
    def para(text,y,width=511,x=42,style=body):
        p=Paragraph(text,style);_,height=p.wrap(width,1000)
        p.drawOn(c,x,y-height)
        return y-height-8
    def table(rows,y,widths,x=42):
        data=[[Paragraph(escape(str(value)),small) for value in row] for row in rows]
        t=Table(data,colWidths=widths,hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8f0f5")),
            ("LINEBELOW",(0,0),(-1,0),.6,colors.HexColor("#86a6bc")),
            ("LINEBELOW",(0,1),(-1,-1),.3,colors.HexColor("#d9e3ea")),
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
            ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)
        ]))
        _,height=t.wrap(sum(widths),1000);t.drawOn(c,x,y-height)
        return y-height-12
    def image(name,x,y,width):
        im=Image.open(ROOT/"figures"/name).convert("RGB")
        height=width*im.height/im.width
        c.drawImage(ImageReader(im),x,y-height,width=width,height=height)
        return y-height
    def code(lines,y,size=8.5):
        c.setFillColor(colors.HexColor("#f0f4f7"))
        height=14*len(lines)+14;c.rect(42,y-height,511,height,fill=1,stroke=0)
        c.setFillColor(colors.HexColor("#173950"));c.setFont("Courier",size)
        for i,line in enumerate(lines):c.drawString(51,y-15-i*14,line)
        return y-height-12
    def finish(number,y):
        measurements.append({"page":number,"content_bottom":round(y,2)})
        if y<35:raise ValueError(f"Page {number} content reaches footer: {y}")
        c.showPage()

    w,h,y=page(1,"讓條件進入圖像：任務、資料與模型")
    y=para("寫下 blue hair red eyes，讓模型產生相符的動漫人臉。原題要求 bash run.sh 接收測試文字，交程式、權重、samples 與最多五頁的 report。[1] 本報告比較兩種 D 訓練方式：只看真圖／假圖，以及另外加入真圖／錯配文字。",y)
    y=para("資料怎麼選？",y,style=heading)
    y=para("原始標籤與影像各 33,431 筆，全部 ID 配對成功。選出剛好一種髮色及一種眼色的 11,418 筆；seed 20171214 切成 train 10,276、validation 1,142。12 種髮色與 11 種眼色合成 23 維 one-hot，132 個組合中觀察到 128 個。[2]",y)
    y=para("此次解碼的 11,421 張原圖都是 96×96 RGB，以 bilinear 縮至 64×64。batch 取出後以 x/127.5-1 放到 [-1,1]，與 G 的 tanh 輸出對齊。標籤取自原始資料；人物側臉、遮眼與裁切偏移都保留在來源預覽。",y)
    y=table([
        ["G 的步驟","張量／參數"],
        ["文字 23→16，接上 z 的 100 維","116 維；Linear→128×4×4"],
        ["四層反卷積","128→64→32→16→3 通道；4→8→16→32→64"],
        ["正規化與輸出","前三個上採樣階段及起點用 BatchNorm/ReLU；最後 tanh"],
        ["G 總參數","413,283"],
        ["D 的影像路徑","3→16→32→64→128 通道；64→32→16→8→4"],
        ["D 的條件路徑","文字 23→16，廣播至 4×4；串接後 1×1 卷積"],
        ["D 輸出／總參數","4×4 卷積→單一線性分數；194,033"]
    ],y,[186,325])
    y=para("測試文字：藍髮藍眼、藍髮綠眼、藍髮紅眼、綠髮藍眼。每題五張，每一欄固定同一份 z；前三列看眼色，第一／第四列看髮色。[2]",y)
    y=para("[1] csie.ntu.edu.tw/~yvchen/f106-adl/A4.html　[2] 原題 Drive 資料與本包 data/profile.json、manifest-full.json、split.npz。模型依 models.py。",y,style=small)
    y=image("conditions.webp",42,y,511)-8
    y=para("四條原始文字的 23 維條件：每列各有一個髮色與一個眼色分量為 1，垂直橘線分開兩組特徵。",y,style=small)
    finish(1,y)

    w,h,y=page(2,"改進方法：把配錯的真圖也交給 D")
    y=para("條件 GAN 同時把文字送入 G 和 D。D 的任務包含「影像與文字是否相符」時，可以加入真圖配錯文字的負例，讓漂亮但答錯題的配對也受到懲罰。這個設計對照 Reed 等人的 GAN-CLS。[3]",y)
    y=table([
        ["分支","D loss"],
        ["matched","0.5 mean[(real-1)²] + 0.5 mean[fake²]"],
        ["mismatch","0.5 mean[(real-1)²] + 0.25 mean[fake²] + 0.25 mean[wrong²]"],
        ["兩組 G","0.5 mean[(fake-1)²]"]
    ],y,[95,416])
    y=para("real、fake、wrong 是 D 的線性分數。這裡採 LSGAN 的 a=0、b=1、c=1 設定。[4] 例如 real=0.8、fake=0.3、wrong=0.7，mismatch D loss=0.02+0.0225+0.1225=0.165；G loss=0.245。",y)
    y=para("wrong 從訓練資料抽另一筆條件，排除與原圖髮色／眼色都相同的組合。主亂數只負責批次和 z，錯配條件用另一個產生器，所以新增負例不會改變兩組的資料與噪音序列。",y)
    y=table([
        ["固定項目","設定"],
        ["資料／batch","相同 train、validation；batch 32；均勻有放回抽樣"],
        ["初始權重／訓練／錯配 seed","20171214 / 20171215 / 20171216"],
        ["評估 z","seed 20171231；5 份 z × 4 題"],
        ["Optimizer","Adam；lr 0.0002；betas (0.5,0.999)"],
        ["預算／選模","4,000 D + 8,000 G；固定最後一步"],
        ["D 更新","G.eval + no_grad；D.train；更新 D"],
        ["G 更新","G.train；D.eval 並凍結 D 參數；每次用新 z 更新 G"]
    ],y,[169,342])
    y=para("兩組分數的尺度隨負例權重而變。若真／假分布相同，matched 的最優分數為 1/2；若錯配負例分布與正配支撐不重疊，mismatch 的正配最優分數為 2/3。判讀時比較同圖的正配／錯配差距，並一起看完整生成格。",y)
    y=para("[3] Reed et al., 1605.05396v2，pp. 4-5。 [4] Mao et al., 1611.04076v3，Eq. 9。實際更新依 train.py，計算例依 mechanics.py、conditional_math.py。",y,style=small)
    finish(2,y)

    w,h,y=page(3,"相同五份 z，保留兩組全部四十張圖",wide=True)
    gap=18;width=(w-84-gap)/2
    y=para("左：matched；右：mismatch。兩組皆為第 4,000 次 D 更新後的模型。每格是 64×64，圖上的四列與五欄一一對齊。",y,width=w-84)
    image("matched-grid.webp",42,y,width)
    bottom=image("mismatch-grid.webp",42+width+gap,y,width)
    y=bottom-14
    y=para("matched 三種眼色幾乎一樣；人物的臉部布局已出現，線條仍模糊。mismatch 的綠髮條件會改變頭髮區域，紅眼條件也使整張圖偏紫、偏亮；藍眼與綠眼仍接近。五官形狀和髮絲有噪點，下一輪可固定同一組格子，逐項比較資料裁切與條件監督。",y,width=w-84)
    y=para("來源：outputs/matched.pt、mismatch.pt 與兩份 arrays.npz；make_figures.py 直接重畫保存的完整輸出。種子與所有條件均在 outputs/results.json。",y,width=w-84,style=small)
    finish(3,y)

    w,h,y=page(4,"把髮色、眼色與多樣性分開量")
    a=result["branches"]["matched"]["final"];b=result["branches"]["mismatch"]["final"]
    metrics=[
        ("驗證正配分數","val_matching_score"),("驗證錯配分數","val_wrong_text_score"),
        ("正配-錯配差距","val_matching_gap"),("換噪音 L1","same_text_noise_l1"),
        ("換眼色 L1","same_z_eye_change_l1"),("換髮色 L1","same_z_hair_change_l1")
    ]
    rows=[["指標","matched","mismatch"]]+[[label,f"{a[key]:.6f}",f"{b[key]:.6f}"] for label,key in metrics]
    rows.append(["最近訓練圖平均 MSE",f'{result["branches"]["matched"]["nearest_training_images"]["mean_mse"]:.6f}',f'{result["branches"]["mismatch"]["nearest_training_images"]["mean_mse"]:.6f}'])
    y=table(rows,y,[251,130,130])
    y=para("驗證分數使用全部 1,142 張真圖。L1 單位為 [-1,1] RGB：噪音取每列十對再平均四列；眼色取前三列的三對、固定 z；髮色取第一／第四列、固定 z。",y,style=small)
    y=image("training-diagnostics.webp",42,y,511)-8
    y=para("比較第 4,000 步的兩組結果，mismatch 的配對差距與換眼色像素變動較大，換噪音的變動較小；圖像的哪個區域改變，仍由測試格直接對照。",y,style=small)
    y=image("mismatch-nearest-3.webp",57,y,481)-8
    y=para("上排是藍髮紅眼生成圖，下排是在 10,276 張訓練圖中按像素 MSE 搜尋的最近原圖。第三張偏紫原圖與生成圖整體色調相近；眼睛細節需再看圖。距離與 ID 保存於 results.json；Notebook 重算保存配對的 MSE。",y,style=small)
    finish(4,y)

    w,h,y=page(5,"重現、下一輪比較與原題交付")
    y=para("解壓實驗包後，先用現成權重產圖，再執行兩本 Notebook。執行過的主 Notebook 重算 33,431 列來源標籤、40 張主輸出、各種 L1、最近原圖距離，以及真實八張小批次的一次 D／兩次 G 更新。歷史 Notebook 另有當年兩份權重的完整條件控制。",y)
    y=code([
        "python -m pip install -r requirements.txt",
        "python generate.py sample_testing_text.txt --out samples",
        "python run_notebook.py",
        "python run_historical_notebook.py",
        "bash run.sh sample_testing_text.txt"
    ],y)
    y=para("完整重訓採原資料與固定切分，新結果另存資料夾：",y)
    y=code([
        "python prepare_data.py --download",
        "python train.py --steps 4000 --batch 32 --out outputs-retrained",
        "python generate.py sample_testing_text.txt \\",
        "  --checkpoint outputs-retrained/mismatch.pt --out samples-retrained"
    ],y,size=8)
    y=para("五頁報告應說清楚模型、改進方法、實驗設定與結果，原題這三項各占 2%。程式占 4%、special mission 占 2%、peer review 占 6%。保留的課頁將 special mission 寫為 TBA，並規定內文與嵌入 slides 衝突時以 slides 為準。[1]",y)
    y=para("下一輪固定測試格，每次比較一項改動：人臉裁切先解決眼睛不可見與偏移；顏色分類輔助目標檢查是否真正改到眼區；平衡條件抽樣則看稀少組合。對每一項同時記錄配對差距、條件 L1、噪音 L1 與全部圖片，讓多樣性與條件控制都看得到。",y)
    y=para("Bonus 的 bonus_cycle.py 提供動漫／真人兩域完整 CycleGAN 訓練與推論；Notebook 已執行合成影像的一次完整四網路更新。G/F loss 為兩向 adversarial + 10×cycle + 5×identity，合計約 18.248640。真人資料從 CelebA 官方頁取得；128×128、6 個 residual blocks、70×70 PatchGAN 與 pool 50 的設定列在 README。[5]",y)
    y=para("來源與檔案",y,style=heading)
    sources=[
        '[1] <link href="https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A4.html" color="#275d7b">原題 A4.html</link>；完整規則、交付路徑、五頁限制。',
        '[2] <link href="https://drive.google.com/drive/folders/1bXXeEzARYWsvUwbW3SA0meulCR3nIhDb" color="#275d7b">原始 Anime Dataset</link>；faces.tar.gz、tags_clean.csv、四行測試文字。',
        '[3] Reed et al., Generative Adversarial Text to Image Synthesis, 1605.05396v2。',
        '[4] Mao et al., Least Squares Generative Adversarial Networks, 1611.04076v3。',
        '[5] Zhu et al., CycleGAN, 1703.10593v1；CelebA 官方頁 mmlab.ie.cuhk.edu.hk/projects/CelebA.html。',
        '本篇數字：outputs/results.json、mechanics.json、fresh-batch.json。歷史來源：github.com/thtang/ADLxMLDS2017/tree/master/hw4；附原作者程式、報告與授權。'
    ]
    for s in sources:y=para(s,y,style=small)
    finish(5,y)
    c.save()
    (ROOT/"outputs/report-layout.json").write_text(json.dumps({"pages":5,"path":path.name,"content":measurements},indent=2),encoding="utf-8")
    print(json.dumps({"pdf":str(path),"bytes":path.stat().st_size,"pages":5,"content":measurements},ensure_ascii=False))
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--font");a=p.parse_args();build(a.font)
