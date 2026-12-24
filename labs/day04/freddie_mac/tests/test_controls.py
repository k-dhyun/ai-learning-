"""실험 조건을 고정하는 코드가 실제 오류를 차단하는지 확인한다."""
import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pandas as pd
from src import data,model,demo

class ControlTests(unittest.TestCase):
    def test_duplicate_key(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'sample_perf_2023.txt'
            row='|'.join(['F23Q10000001','202301','100','00','1']+['']*30)
            path.write_text(row+'\n'+row)
            with self.assertRaisesRegex(ValueError,'중복'):
                data.read({'perf':(path,path.name)},'perf',{})

    def test_input_columns(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'sample_perf_2023.txt'
            path.write_text('1|2|3')
            with self.assertRaisesRegex(ValueError,'열 수'):
                data.read({'perf':(path,path.name)},'perf',{})

    def test_resume(self):
        # 이미 저장한 체크포인트가 있다면 두 번째 호출은 학습 함수를 한 번도 부르지 않아야 한다.
        with TemporaryDirectory() as d:
            out=Path(d); root=out/'data'; root.mkdir()
            demo.create(root)
            c=json.loads(Path('config.json').read_text())
            c.update(epochs=1,seeds=[17],months=[3,36])
            data.convert(data.sources(root),root)
            data.build(root,c)
            args=(out,c,3,'lstm','train','cpu','CD')
            model.run(*args)
            with patch('src.model.neural',side_effect=AssertionError('중복 학습')):
                model.run(*args)
            with self.assertRaisesRegex(ValueError,'검증부터'):
                model.run(out,c,3,'lstm','evaluate','cpu','CD')

    def test_future_rows_not_in_preparation(self):
        rows=[]
        for i,split in enumerate(['train','train','val','test']):
            rows.append(dict(split=split,score=650+i,**{k:1.0+i for k in data.BASE}))
        f=pd.DataFrame(rows)
        before=model.matrix(f,'B',True).iloc[:2]
        f.loc[3,'score']=850
        f.loc[3,'dti']=99999
        f.loc[3,'occ']=404
        after=model.matrix(f,'B',True).iloc[:2]
        pd.testing.assert_frame_equal(before,after)
