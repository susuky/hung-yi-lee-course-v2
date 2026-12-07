from pathlib import Path
from copy import deepcopy
import json

ROOT = Path(__file__).resolve().parent
LAB = ROOT / 'assets/labs/conference_asr_separation_2020'
OUT = LAB / 'worsewer'
OUT.mkdir(parents=True, exist_ok=True)

default = {
 'W01': {'reference': 'the food in taiwan is really tasty'.split(),
         'hypotheses': ['the foot in taiwan is really tasty'.split(), 'the food taiwan tasty'.split()]},
 'W02': {'references': [['the food in taiwan is really tasty'.split()], ['this song sounds very good'.split()]],
         'systems': [{'name': 'short', 'hypotheses': ['the food in taiwan is tasty'.split(), 'this song sounds good'.split()]},
                     {'name': 'substitution', 'hypotheses': ['the foot in taiwan is really tasty'.split(), 'this song sounds very good'.split()]}],
         'max_order': 4},
 'W03': {'labels': ['food', 'meal', 'music', 'foot'],
         'embeddings': [[1, 0], [.8, .6], [0, 1], [-1, 0]],
         'hidden': [.6, .8], 'projection': [[1, .2], [-.1, .9]], 'bias': [.05, -.05],
         'target': 0, 'temperature': .5, 'learning_rate': .12},
 'W04': {'labels': ['food', 'meal', 'music', 'foot'],
         'embeddings': [[1, 0], [.8, .6], [0, 1], [-1, 0]], 'projected': [.81, .61],
         'target': 0, 'temperatures': [1, .5, .1], 'vocabulary_sizes': [4, 8000],
         'positive_scales': [.5, 1, 3]},
 'W05': {'speech_states': [[1, 0], [0, 1], [.6, .8]],
         'source_states': [[.7, .5], [.1, .9]], 'query': [.6, -.4],
         'target_weight': [[.4, -.2, .3, .1], [-.3, .5, -.2, .4], [.1, .2, -.4, -.1]],
         'target_bias': [.1, -.1, .05], 'target_labels': ['food', 'song', 'foot'], 'target': 0,
         'embeddings': [[1, 0], [.8, .6], [0, 1], [-1, 0]], 'source_targets': [0, 2],
         'temperature': .5, 'alpha': .4, 'beta': 1, 'learning_rate': .08},
 'W06': {'labels': ['anchor-A', 'anchor-B', 'anchor-C', 'word-D', 'word-E', 'word-F'],
         'source_vectors': [[1, 0], [0, 1], [.6, .8], [.8, .6], [-.6, .8], [-.8, -.6]],
         'target_vectors': [[0, 1], [-1, 0], [-.8, .6], [-.6, .8], [-.8, -.6], [.6, -.8]],
         'gold_indices': [0, 1, 2, 3, 4, 5], 'anchor_indices': [0, 1, 2],
         'evaluation_indices': [3, 4, 5], 'neighbors': 2},
}
custom = deepcopy(default)
custom['W01'] = {'reference': 'we enjoy good food'.split(),
                 'hypotheses': ['we really enjoy good food today'.split(), 'we enjoy food'.split(),
                                'we enjoy good good good good good good food'.split()]}
custom['W02'] = {'references': [['the food in taiwan is really tasty'.split(), 'taiwan has very tasty food'.split()],
                              ['this song sounds very good'.split(), 'this music sounds very good'.split()]],
                 'systems': [{'name': 'rephrased', 'hypotheses': ['taiwan has very tasty food'.split(), 'this music sounds good'.split()]},
                             {'name': 'repeated', 'hypotheses': ['the food food in taiwan is really tasty'.split(), 'this song sounds very good'.split()]}],
                 'max_order': 4}
custom['W03'].update({'hidden': [.8, -.3], 'projection': [[.7, -.1], [.2, .8]],
                      'bias': [-.04, .12], 'target': 1, 'temperature': .25, 'learning_rate': .04})
custom['W04'].update({'projected': [.55, .04], 'target': 1, 'temperatures': [2, .4, .08],
                      'positive_scales': [.25, 1, 4]})
custom['W05'].update({'speech_states': [[.8, .2], [-.2, 1], [.5, -.5]],
                      'source_states': [[.9, .1], [.3, .7]], 'query': [-.3, .7],
                      'target_bias': [-.08, .12, 0], 'target': 1, 'source_targets': [1, 2],
                      'temperature': .3, 'alpha': .7, 'beta': .8, 'learning_rate': .05})
custom['W06'].update({'source_vectors': [[1, .2], [.1, 1], [.7, .6], [.9, .4], [-.3, .9], [-.9, -.4]],
                      'target_vectors': [[.12, 1], [-1, .12], [-.58, .73], [-.24, .94], [-.88, -.25], [.46, -.86]],
                      'neighbors': 3})

for name, config in [('default', default), ('custom', custom)]:
    (OUT / f'inputs-{name}.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(name, list(config))
