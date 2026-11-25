# PyTorch CTCLoss：本課使用的 reduction 定義

來源：https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html

閱讀範圍：CTCLoss 類別簽章與 reduction 參數段落；透過官方文件搜尋內容核對。

預設 blank=0、reduction=mean。mean 先將每筆 loss 除以其 target length，再對 batch 取平均。none 保留逐筆 loss，sum 將逐筆 loss 相加。

本課 T02 使用單句 −log P(Y|H)，相當於不除 target length 的值；講義與 Notebook 均標明此尺度。
