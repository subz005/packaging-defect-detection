from app.agent import _avg, _top, build_report
from app.config import calculate_loss, threshold_for_class


def test_loss_formula_is_additive_and_severity_weighted():
    minor = calculate_loss(quantity=1, severity='minor', product_type='Carton Box')
    critical = calculate_loss(quantity=1, severity='critical', product_type='Carton Box')
    assert critical['total_loss'] > minor['total_loss'] > 0
    expected = minor['product_loss'] + minor['returned_product_loss'] + minor['transport_cost'] + minor['petrol_cost'] + minor['manpower_waste']
    assert abs(minor['total_loss'] - expected) < 0.02


def test_agent_helpers_and_report():
    rows=[{'status':'FAIL','product_type':'Carton Box','defect_type':'Carton Damage','confidence':.8,'total_loss':100,'severity':'major','batch_id':'C-1'},
          {'status':'PASS','product_type':'Carton Box','defect_type':'No Defect','confidence':1,'total_loss':0,'severity':'minor','batch_id':'C-1'}]
    assert _avg(rows,'confidence') == .9
    assert 'Carton Box' in _top(rows,'product_type')
    report=build_report(rows)
    assert 'Failed quantity: 1' in report and 'Estimated total loss' in report


def test_critical_class_threshold_is_lower():
    assert threshold_for_class('steel_defect') < threshold_for_class('paper_cardboard_defect')
