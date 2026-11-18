# Hill Cipher 2021 — peer review map

Lesson draft: sources/notes/20261116-sixtysecond-hill-cipher2021-lesson.json
50 main sections + 6 practice sections, 36 full written solutions, 24 MC.
Images: 22 original frames, 6 native official pages, 24 calculated diagrams.

## Data
Core experiments/hill_cipher2021.py, figures experiments/hill_cipher2021_figures.py.
Each output folder uses arrays.npz and results.json. Array keys are case__array.
Main and notebook-seed86: 24 source/extension cases plus 10 newly generated roundtrips, 200 arrays and 2655 values each.
Notebook custom-arrays.npz/custom-results.json: 21 controls, 51 parameter fields, 129 arrays, 1774 values.
Author-controls: 24 modified cases, 57 changed parameter fields, 152 arrays, 1684 values.
Practice: 36 groups, 137 arrays, 916 values, independently derived using SymPy exact arithmetic.
All are under experiments/output/hill-cipher-homework-2021/.

## Source issues to verify
Original C[0,4]=13 is wrong: 4*15+9*15-2*11=173≡18 mod31.
Correct ciphertext !YDLXM.?RHOMSLPT_P; original 13 decrypts to THIS_IS_AN_ASLRE..
Use A=[[4,9,-2],[3,5,7],[1,-6,11]], det200, inverse scalar20.
Basis plaintext BAAABAAAB encrypts to EDBJFZ?HL.
Current PDF left sample differs from video left sample; body labels them.
Official main takes six lines including the blank third line; output has four lines, starting with the student ID.
Original util.py np.mod(det**29,31) overflows on NumPy2.5.4.
Official files remain in sources/code/la2021-hill-cipher-official/.
The new runnable solution is experiments/hill_cipher2021_solution.py.
Both official samples were actually run through the original main.py with the new decode/get_key.
Original files and outputs: .qa/20261116-sixtysecond-hill-cipher2021-official-main-runs/.

## Independent review targets
Check all main/seed86 arrays, notebook control outputs and exercise results against independent formulas.
Read all 52 adopted images and the executed Notebook outputs at native size.
Modify all 21 notebook controls and inspect generated plots. Existing author changes include a 2x2 modulo26 inverse, swapped first pivot, missing/complete known bases and a singular key.
Read all body/practice/MC prose, numerical matrices and filenames.
Source review, source-exact-checks, author-numeric-checks, practice-numeric-checks and notebook-run reports share the prefix sources/notes/20261116-sixtysecond-hill-cipher2021.


## 獨立互審完成

/root/resume54_peer：passed。953 個陣列、11,150 個值；實改51參數／23格；96張唯一圖；50節正文、36全解、24MC。四處圖面 finding 已閉合，詳見 20261116-sixtysecond-hill-cipher2021-peer-computed-notebook-review.json。剩正式整合與瀏覽器檢查。
