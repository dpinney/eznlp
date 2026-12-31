"""A real spawn worker with a tiny stand-in for a downloaded NER model."""
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace


class Predictor:
    def predict(self, document, merge_tokens):
        assert merge_tokens and os.environ['DISABLE_V2_BEHAVIOR'] == '1'
        assert os.getpid() != int(os.environ['TEST_CALLER_PID'])
        if document == 'bad input':
            raise ValueError('invalid document')
        return [('Town ' + str(i), 'LOC') for i in range(20000)] + [('Town 0', 'LOC')]


# A spawned interpreter imports this file again before importing eznlp.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.modules['ktrain'] = SimpleNamespace(text=SimpleNamespace(shallownlp=SimpleNamespace(NER=Predictor)))
sys.modules['requests'] = SimpleNamespace()
sys.modules['textract'] = SimpleNamespace()
import eznlp

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    os.environ['TEST_CALLER_PID'] = str(os.getpid())
    before = os.environ.get('DISABLE_V2_BEHAVIOR')
    if sys.argv[1] == 'large':
        result = eznlp.named_entities('large input')
        assert result == {('Town ' + str(i), 'LOC') for i in range(20000)}
    else:
        try:
            eznlp.named_entities('bad input')
        except ValueError as error:
            assert str(error) == 'invalid document'
        else:
            raise AssertionError('Worker failure was swallowed')
    assert os.environ.get('DISABLE_V2_BEHAVIOR') == before
    assert not multiprocessing.active_children()
