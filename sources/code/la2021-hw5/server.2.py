from typing import Tuple
import numpy as np



attrs = ["AMB_TEMP", "CH4", "CO", "NMHC", "NO", "NO2", "NOx", "O3", "PM10", "PM2.5",
         "RAINFALL", "RH", "SO2", "THC", "WD_HR", "WIND_DIREC", "WIND_SPEED", "WS_HR"]
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])



def get_N_hours_feat_test(month_data: np.ndarray, N: int,) -> Tuple[np.ndarray, np.ndarray]:
    """ Get features of N hours. """

    #                               month_data.shape = (num_of_date,  18, 24)
    data  = month_data.transpose((0, 2, 1))  # shape = (num_of_date,  24, 18)
    data  = data.reshape(-1, 18)             # shape = (num_of_date * 24, 18)
    label = data[:, attrs.index("PM2.5")]
    total_hours = len(label)

    # To discuss without `w0`,
    #     please change `N * 18 + 1` to `N * 18`!
    feats = np.empty([0, N * 18 + 1])
    for i in range(0, total_hours - N, N + 1):  # TODO: Hide answer
        # Adding `w0`. To discuss without `w0`,
        #     please comment the next command!
        #     (split into 2 lines by default)--------|
        cur_feat = np.append(                      # <
            data[i : i + N].flatten(), [1])[None]  # <
        feats = np.concatenate([feats, cur_feat])

    label = label[N :: N + 1]

    return feats, label


def read_test_csv(fileName: str, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """ A utility function for reading the testing data in CSV format. `isval` is for validation. """

    test_days = DAYS - 22
    cumul_days = [sum(test_days[:i]) for i in range(1, 12 + 1)]

    data = (np.genfromtxt(fileName, delimiter=',', skip_header=1)[:, 3:].astype(str).reshape(-1, 18, 24))

    test_X, test_Y = get_N_hours_feat_test(data[:cumul_days[0]], N)

    for i in range(1, 12):
        X, Y = get_N_hours_feat_test(data[cumul_days[i - 1] : cumul_days[i]], N)
        test_X, test_Y = np.concatenate((test_X, X), axis=0), np.concatenate((test_Y, Y), axis=0)

    return test_X, test_Y


def golden_MSE(pred_Y: np.ndarray, real_Y: np.ndarray,) -> float:
    """ Return the MSE by predicted and real data. """
    return ((pred_Y - real_Y) ** 2).mean()


def read_test_ans_csv(fileName, N):
    with open(fileName) as f:
        assert N == int(f.read().split('\n')[0].split(',')[0].split('|')[-1]), "N wrong!"
    return np.genfromtxt(fileName, delimiter=',', skip_header=1).astype(float)[:, 1:].squeeze()


def compare_hidden_data(N, test_filename, uploaded_filename):  ###
    _, golden_answer = read_test_csv(test_filename, N)
    student_answer = read_test_ans_csv(uploaded_filename, N)
    MSE_error = golden_MSE(student_answer, golden_answer.astype(float))
    return MSE_error



if __name__ == '__main__':
    import sys
    N, uploaded_filename, golden_filename = sys.argv[1 : 1 + 3]
    N = int(N)
    print("Your MSE (with N = {}) = {:.4f}.".format(
        N, compare_hidden_data(N, golden_filename, uploaded_filename)))
