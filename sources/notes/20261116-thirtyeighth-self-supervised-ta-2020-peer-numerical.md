# 自監督學習：獨立數值覆核

狀態：passed。12份NPZ、168個陣列、510,380個保存值；216組比較、511,538個比較值。

以PyTorch自動微分重算全部602個保存狀態與600次SGD更新關係。MLM選取位置、XLNet遮罩、ELECTRA目標、BART五種擾動、遮罩重建、色彩分布、拼圖間距、CPC事件枚舉與SimCLR雙側梯度逐項覆核。

CPC全部17個座標與SimCLR全部18個座標另用中央差分；兩個332參數網路各查3個首步座標。沒有新增模型訓練。

    {
      "mlm": {
        "loss": 1.814990552013803,
        "loss_sum": 54.44971656041409,
        "changed": 26,
        "random_collision": 1
      },
      "xlnet": {
        "loss": 1.1683067261501416,
        "targets_one_based": [
          3,
          1
        ],
        "query_attention_softmax_computed": false
      },
      "electra": {
        "generator_mean": 0.9933198412052942,
        "discriminator_mean": 0.31602726697722144,
        "sum_objective": 80.99345642671594
      },
      "colorization": {
        "loss": 0.886941378500559,
        "weighted_loss": 2.01782233318309,
        "selected_weight": 2.2750346100599907
      },
      "reconstruction": {
        "loss": 0.07500000000000001
      },
      "jigsaw": {
        "exact_expected_gap": 11.0,
        "saved_mean": 11.916666666666666,
        "comparison_A_pairs": [
          4,
          4,
          2
        ],
        "comparison_B_pairs": [
          3,
          3,
          3
        ]
      },
      "cpc": {
        "loss": 1.1370147149496446,
        "mutual_information": 0.22405587015603382,
        "bounds": [
          {
            "N": 2,
            "loss": 0.5805496611245703,
            "bound": 0.112597519435375
          },
          {
            "N": 3,
            "loss": 0.9476296966854092,
            "bound": 0.1509825919827006
          },
          {
            "N": 4,
            "loss": 1.2163860025259126,
            "bound": 0.16990835859397801
          },
          {
            "N": 6,
            "loss": 1.6032879655723709,
            "bound": 0.1884715036556841
          }
        ],
        "finite_difference17_max_error": 1.404884819589114e-10
      },
      "simclr": {
        "loss": 0.2678684733652162,
        "ideal120_loss": 0.1816115326793598,
        "temperature_losses": [
          5.757665741489383e-09,
          6.890764861762305e-05,
          0.010648254079953068,
          0.2678684733652162,
          0.7239808363548756,
          1.1120974331515088
        ],
        "scaling_loss_difference": -5.551115123125783e-17
      },
      "toy-random": {
        "loss_initial": 0.6800716029688815,
        "loss_final": 0.18219083729398136,
        "gradient_norm_initial": 4.400200681376914,
        "gradient_norm_final": 0.004716698981963261,
        "first_representation_deviation_over_1e6": 0,
        "first_loss_change_over_1e6": 1,
        "loss_increases": 0,
        "material_loss_increases": 0,
        "saved_positive_step_indices": [],
        "saved_positive_increments": [],
        "first_12_losses": [
          0.6800716029688815,
          0.3358990487780502,
          0.30085146586806294,
          0.2121070897551094,
          0.18866614066839568,
          0.1850399765619413,
          0.1843714543489893,
          0.18424397803172696,
          0.18419434235014845,
          0.18415708844365217,
          0.18412257010640617,
          0.18408942295440692
        ]
      },
      "toy-collapsed": {
        "loss_initial": 1.6094379124341003,
        "loss_final": 0.18179949959709318,
        "gradient_norm_initial": 2.3897963020453942e-15,
        "gradient_norm_final": 0.002095389216473228,
        "first_representation_deviation_over_1e6": 6,
        "first_loss_change_over_1e6": 7,
        "loss_increases": 4,
        "material_loss_increases": 3,
        "saved_positive_step_indices": [
          1,
          9,
          19,
          20
        ],
        "saved_positive_increments": [
          4.440892098500626e-16,
          0.779176207885821,
          0.06538035755881733,
          0.05868705061829438
        ],
        "first_12_losses": [
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124341003,
          1.609437912433781,
          1.6094379042668623,
          1.609187289718866,
          0.6283876536384847,
          1.4075638615243058,
          1.2716497186544766,
          1.0402651625417552
        ]
      }
    }
