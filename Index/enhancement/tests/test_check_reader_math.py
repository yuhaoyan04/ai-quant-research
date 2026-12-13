import unittest
from check_reader_math import extract_formulas,policy_errors,html_fixture,validate_markdown_roundtrip


class ReaderMath(unittest.TestCase):
    def test_code_and_escaped_dollars_not_extracted(self):
        text='价格\\$5，`$not_math$`。公式$x_i$。\n```bash\necho "$NO"\n```\n$$\ny=\\frac{1}{2}\n$$\n'
        rows=extract_formulas(text)
        self.assertEqual([f.latex for f in rows],['x_i',r'y=\frac{1}{2}'])
        self.assertEqual([f.display for f in rows],[False,True]);self.assertEqual(policy_errors(text,rows),[])

    def test_display_delimiters_must_have_own_lines(self):
        source='$$x=y$$';rows=extract_formulas(source)
        self.assertIn('display delimiters',';'.join(policy_errors(source,rows)))

    def test_operatorname_and_macro_definitions_are_rejected(self):
        for command in ['operatorname','def','gdef','newcommand','renewcommand','let','input','href']:
            source='$\\'+command+'{x}$'
            self.assertIn('forbidden macro',';'.join(policy_errors(source,extract_formulas(source))))

    def test_basic_roman_and_aligned_are_accepted(self):
        source=r'Inline $\mathrm{sd}(r)$.'+'\n$$\n'+r'\begin{aligned}a&=\frac{1}{2}\\b&=\sqrt{252}\end{aligned}'+'\n$$\n'
        self.assertEqual(policy_errors(source,extract_formulas(source)),[])

    def test_unmatched_alignment_environment_is_rejected(self):
        for latex in [r'\end{aligned}',r'\begin{aligned}x&=1',r'\begin{aligned}x&=1\end{other}']:
            source='$$\n'+latex+'\n$$\n'
            self.assertTrue(any('environment' in e for e in policy_errors(source,extract_formulas(source))))

    def test_alignment_tokens_outside_environment_are_rejected(self):
        for latex in [r'x&=1',r'x=1\\y=2']:
            source='$$\n'+latex+'\n$$\n'
            self.assertIn('alignment token outside',';'.join(policy_errors(source,extract_formulas(source))))

    def test_unclosed_and_multiline_inline_rejected(self):
        for source in ['unclosed $x','inline $x\ny$']:
            with self.assertRaises(ValueError):extract_formulas(source)

    def test_unknown_macro_braces_and_raw_CJK_rejected(self):
        for source,reason in [('$\\unknown{x}$','non-basic'),('$x_{1$','unbalanced'),('$现金/2$','CJK')]:
            self.assertIn(reason,';'.join(policy_errors(source,extract_formulas(source))))

    def test_markdown_roundtrip_rejects_percent_and_underscore_damage(self):
        source=r'$\mathrm{clip}_{1\%,99\%}(y_{i,t})$'
        expected=extract_formulas(source)
        for rendered in [source.replace(r'\%','%'),source.replace('}_{','}{')]:
            with self.assertRaises(ValueError):validate_markdown_roundtrip(expected,rendered)
        self.assertEqual(validate_markdown_roundtrip(expected,source)['changed_formulas'],0)

    def test_markdown_roundtrip_rejects_table_truncation(self):
        source=r'$(\sum_i|w_i-b_i|+c)/2\le0.04$'
        with self.assertRaises(ValueError):validate_markdown_roundtrip(extract_formulas(source),r'$(\sum_i')

    def test_json_script_payload_is_escaped(self):
        source='文字<script>alert(1)</script>，$x$。\n$$\ny=z\n$$\n'
        page=html_fixture(source,extract_formulas(source))
        self.assertNotIn('<script>alert(1)',page)
        self.assertIn('\\u003cscript\\u003e',page)
        self.assertIn('READERMATHSLOT1END',page)


if __name__=='__main__':unittest.main()
