# 自監督學習：獨立數值覆核

狀態：passed。12份NPZ、168個陣列、510,380個保存值；216組比較、511,538個比較值。

以PyTorch自動微分重算全部602個保存狀態與600次SGD更新關係。MLM選取位置、XLNet遮罩、ELECTRA目標、BART五種擾動、遮罩重建、色彩分布、拼圖間距、CPC事件枚舉與SimCLR雙側梯度逐項覆核。

CPC全部17個座標與SimCLR全部18個座標另用中央差分；兩個332參數網路各查3個首步座標。沒有新增模型訓練。

    {
      "mlm": {
        "loss": 2.087855625930009,
        "loss_sum": 62.63566877790026,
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
        "saved_mean": 12.25,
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
        "loss_initial": 0.4133460052784114,
        "loss_final": 0.18168771826333532,
        "gradient_norm_initial": 4.33853293889996,
        "gradient_norm_final": 0.0016500405117832035,
        "first_representation_deviation_over_1e6": 0,
        "first_loss_change_over_1e6": 1,
        "loss_increases": 1,
        "material_loss_increases": 1,
        "saved_positive_step_indices": [
          1
        ],
        "saved_positive_increments": [
          0.38880033973848777
        ],
        "first_12_losses": [
          0.4133460052784114,
          0.8021463450168994,
          0.6268772093713678,
          0.2146156875760107,
          0.19174888534156176,
          0.185547116135908,
          0.18342471081006462,
          0.1826118936131659,
          0.18226722410018592,
          0.18210183212860495,
          0.18201241140616453,
          0.18195951503088323
        ]
      },
      "toy-collapsed": {
        "loss_initial": 1.6094379124341003,
        "loss_final": 0.18170436043220375,
        "gradient_norm_initial": 2.3399371791313928e-15,
        "gradient_norm_final": 0.0014294806929577026,
        "first_representation_deviation_over_1e6": 5,
        "first_loss_change_over_1e6": 7,
        "loss_increases": 5,
        "material_loss_increases": 3,
        "saved_positive_step_indices": [
          1,
          2,
          10,
          15,
          16
        ],
        "saved_positive_increments": [
          4.440892098500626e-16,
          2.220446049250313e-16,
          0.061663029532613045,
          0.0010658331132931131,
          0.015510497361287456
        ],
        "first_12_losses": [
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124341003,
          1.6094379124340998,
          1.6094379124183777,
          1.609437313499168,
          1.587356014934347,
          0.7592278526648216,
          0.5891757051042384,
          0.6508387346368513,
          0.4799230449400705
        ]
      }
    }
