import unittest
import pandas as pd
from evolvelab.analysis import recommendation_analysis

class DescriptiveAnalysisTests(unittest.TestCase):
    def test_position_denominator_and_mutation_order_groups(self):
        artifact={'trials':[{'recommendations':[
            {'method':'model','key':'VDGV','n_mutations':0,'fitness':1.,'predicted_fitness':.9},
            {'method':'model','key':'ADGV','n_mutations':1,'fitness':2.,'predicted_fitness':1.1},
            {'method':'model','key':'AEGV','n_mutations':2,'fitness':3.,'predicted_fitness':1.4}]}]}
        pool=pd.DataFrame({'key':['VDGV','ADGV']})
        result=recommendation_analysis(artifact,pool)
        sites={r['position']:r for r in result['position_analysis']}
        self.assertAlmostEqual(sites[39]['mutation_rate'],2/3)
        self.assertAlmostEqual(sites[40]['mutation_rate'],1/3)
        self.assertEqual(sites[41]['n_mutated'],0)
        self.assertEqual(sum(r['n_recommendations'] for r in result['mutation_order_descriptive']),3)
        self.assertEqual(len(result['notes']),4)
