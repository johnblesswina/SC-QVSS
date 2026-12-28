import tumour_exp as t, pershare as s
t.library,t.send,t.mapcost=s.library,s.send,s.mapcost     # top level: also applied in worker processes
if __name__=='__main__': t.main('_pershare')
