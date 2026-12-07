export PYTHONUTF8=1 FETCH_TMP="$PWD/chisco_tmp"
P=/f/codes/wahid-project21/.venv/Scripts/python
$P -u code/v11_final_fetch.py chisco chisco_raw sub-01 sub-02 > chisco_fetch.log 2>&1 || { echo FETCH_FAILED; exit 1; }
$P -u code/v11_final_convert2.py chisco chisco_raw ep/chisco > chisco_convert.log 2>&1
echo CONVERT_DONE; cat chisco_convert.log
