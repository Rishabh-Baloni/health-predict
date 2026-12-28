from healthpredict.batch import show_batch
from healthpredict.check_page import show
from healthpredict.fields import PARKINSONS

show(PARKINSONS, many=("Many people, from a file", show_batch))
