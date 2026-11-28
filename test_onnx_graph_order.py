import unittest
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from onnx_graph_order import order_graph


class GraphOrderTests(unittest.TestCase):
    def test_if_capture_orders_outer_producer_and_preserves_both_branches(self):
        then=helper.make_graph([helper.make_node('Identity',['captured'],['then_y'])],
                               'then',[],[helper.make_tensor_value_info('then_y',TensorProto.FLOAT,[1])])
        otherwise=helper.make_graph([helper.make_node('Neg',['captured'],['else_y'])],
                                    'else',[],[helper.make_tensor_value_info('else_y',TensorProto.FLOAT,[1])])
        conditional=helper.make_node('If',['condition'],['result'],name='conditional',then_branch=then,else_branch=otherwise)
        producer=helper.make_node('Identity',['input'],['captured'],name='producer')
        graph=helper.make_graph([conditional,producer],'outer',
            [helper.make_tensor_value_info('input',TensorProto.FLOAT,[1]),
             helper.make_tensor_value_info('condition',TensorProto.BOOL,[])],
            [helper.make_tensor_value_info('result',TensorProto.FLOAT,[1])])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=10)
        with self.assertRaises(onnx.checker.ValidationError):onnx.checker.check_model(model)
        order_graph(model.graph)
        onnx.checker.check_model(model)
        self.assertEqual(model.graph.node[0].name,'producer')
        session=ort.InferenceSession(model.SerializeToString(),providers=['CPUExecutionProvider'])
        for condition,value in [(True,2.),(False,-2.)]:
            actual=session.run(None,{'input':np.array([2.],dtype=np.float32),'condition':np.array(condition)})[0]
            np.testing.assert_array_equal(actual,np.array([value],dtype=np.float32))

    def test_missing_dependency_rejected(self):
        graph=helper.make_graph([helper.make_node('Identity',['missing'],['output'],name='bad')],
                                'bad',[],[helper.make_tensor_value_info('output',TensorProto.FLOAT,[1])])
        with self.assertRaises(ValueError):order_graph(graph)


if __name__=='__main__':unittest.main()
