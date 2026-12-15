"""Different wording must retrieve its named topic without overriding NLI."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from pdf_evidence import coverage_topic, retrieve, check_pdf_answer, document_acronyms, normalize_verified_acronyms, split_statements


class TaxonomyRetrievalTests(unittest.TestCase):
    def test_attached_bullets_removed_without_losing_negation_or_numbers(self):
        self.assertEqual(split_statements('-Command Line Interface is not free.\n–It costs 20 dollars.'),
                         ['Command Line Interface is not free.', 'It costs 20 dollars.'])
        self.assertEqual(split_statements('-20 degrees is cold.'), ['-20 degrees is cold.'])

    def test_coverage_claim_reserves_named_overview(self):
        chunks = [{'page': n, 'excerpt': 'Command Line Interface commands commands Interface.'}
                  for n in [4, 4, 5]]
        chunks.append({'page': 3, 'excerpt': 'We will learn Command Line Interface. Graphical User Interface. Other topics.'})
        found = retrieve(chunks, 'Command Line Interface is a type of interface listed in the lecture.')
        self.assertEqual(len(found), 3)
        self.assertIn(3, [c['page'] for c in found])

    def setUp(self):
        self.chunks=[
            {'page':4,'excerpt':'Command Line Interfaces (CLI) require commands typed at a prompt. Interface types and interfaces.'},
            {'page':3,'excerpt':'We will learn Graphical User Interface. WIMP, Web and Mobile.'},
            {'page':7,'excerpt':'Graphical User Interfaces (GUI). Macintosh and Windows.'}]

    def test_forward_and_reverse_membership_find_named_subject(self):
        for claim in [
            'Graphical User Interfaces are a type of interface.',
            'Graphical User Interface (GUI) is a type of interface listed in the lecture.',
            'The Graphical User Interface is a kind of interface.',
            'One type of interface is the Graphical User Interface.',
            'The course covers Graphical User Interfaces.']:
            with self.subTest(claim=claim):
                found=retrieve(self.chunks,claim,'What type interfaces are there?')
                self.assertTrue(found)
                self.assertNotIn(4,[c['page'] for c in found])
                self.assertIn(3,[c['page'] for c in found])
                self.assertEqual(coverage_topic(claim),['graphical','user','interface'])

    def test_other_taxonomies_are_not_tied_to_gui(self):
        for claim,expected in [('Low-fidelity prototypes are a type of prototype.',['low','fidelity','prototype']),
                               ('Distributed systems are a category of system.',['distributed','system'])]:
            self.assertEqual(coverage_topic(claim),expected)

    def test_negation_exclusivity_and_details_are_not_erased(self):
        for claim in ['Graphical User Interfaces are not a type of interface.',
                      'Graphical User Interfaces are the only type of interface.',
                      'Graphical User Interfaces are a type of interface that requires payment.',
                      'Graphical User Interfaces are a type of interface costing 20 dollars.']:
            self.assertEqual(coverage_topic(claim),[])

    def test_missing_topic_never_falls_back_to_unrelated_page(self):
        self.assertEqual(retrieve(self.chunks,'Olfactory User Interfaces are a type of interface.'),[])

    def test_retrieval_does_not_change_claim_or_force_pass(self):
        claim='Graphical User Interfaces are a type of interface.'
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1}
        result=check_pdf_answer(b'',claim,'',verify,SimpleNamespace,Mock(),
            pages=[{'page':3,'text':'We will learn Graphical User Interface.'}])
        self.assertEqual(result['verdict'],'BLOCK')
        self.assertTrue(verify.called)
        self.assertEqual(verify.call_args.args[0].response,claim)

    def test_acronym_normalization_requires_document_confirmation(self):
        aliases=document_acronyms([{'page':7,'text':'Graphical User Interfaces (GUI)\nCommand Line Interfaces (CLI)'}])
        claim='Graphical User Interface (GUI) is not a type of interface costing 20 dollars.'
        self.assertEqual(normalize_verified_acronyms(claim,aliases),
                         'Graphical User Interface is not a type of interface costing 20 dollars.')
        self.assertEqual(normalize_verified_acronyms(claim,set()),claim)
        wrong='Graphical User Interface (GUX) is a type of interface.'
        self.assertEqual(normalize_verified_acronyms(wrong,aliases),wrong)

    def test_normalization_is_auditable_and_never_forces_pass(self):
        claim='Graphical User Interface (GUI) is a type of interface.'
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1}
        result=check_pdf_answer(b'',claim,'',verify,SimpleNamespace,Mock(),
            pages=[{'page':7,'text':'Graphical User Interfaces (GUI).'}])
        check=result['checks'][0]
        self.assertEqual(check['statement'],claim)
        self.assertEqual(check['model_statement'],'Graphical User Interface is a type of interface.')
        self.assertIn('claim_normalization',check)
        self.assertEqual(result['verdict'],'BLOCK')


if __name__=='__main__':unittest.main()
