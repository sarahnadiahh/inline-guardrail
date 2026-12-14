import unittest
from types import SimpleNamespace
from train_nli import configure_trainable_layers,set_training_mode


class LayerFreezingTests(unittest.TestCase):
    def test_gradient_update_changes_head_and_upper_layers_only(self):
        import torch
        from torch import nn
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__();self.embeddings=nn.Linear(3,3)
                self.encoder=nn.Module();self.encoder.layer=nn.ModuleList([nn.Linear(3,3) for _ in range(4)])
            def forward(self,x):
                x=self.embeddings(x)
                for layer in self.encoder.layer:x=layer(x)
                return x
        class Model(nn.Module):
            def __init__(self):super().__init__();self.base_model=Backbone();self.classifier=nn.Linear(3,3)
            def forward(self,x):return self.classifier(self.base_model(x))
        torch.manual_seed(3);model=Model()
        before={k:v.detach().clone() for k,v in model.named_parameters()}
        stats=configure_trainable_layers(model,2)
        set_training_mode(model,2)
        self.assertFalse(model.base_model.embeddings.training)
        self.assertFalse(model.base_model.encoder.layer[0].training)
        self.assertTrue(model.base_model.encoder.layer[3].training)
        self.assertTrue(model.classifier.training)
        self.assertLess(stats['trainable_parameters'],stats['total_parameters'])
        optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.1)
        model(torch.ones(2,3)).square().sum().backward();optimizer.step()
        for name,p in model.named_parameters():
            if name.startswith(('base_model.embeddings.','base_model.encoder.layer.0.','base_model.encoder.layer.1.')):
                self.assertIsNone(p.grad);self.assertTrue(torch.equal(p,before[name]))
        self.assertFalse(torch.equal(model.classifier.weight,before['classifier.weight']))
        self.assertFalse(torch.equal(model.base_model.encoder.layer[3].weight,before['base_model.encoder.layer.3.weight']))

    def test_invalid_layer_count_is_rejected(self):
        model=SimpleNamespace(base_model=SimpleNamespace(encoder=SimpleNamespace(layer=[1,2])))
        with self.assertRaises(ValueError):configure_trainable_layers(model,3)


if __name__=='__main__':unittest.main()
