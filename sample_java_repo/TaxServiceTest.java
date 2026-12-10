/**
 * Standalone runnable tests for TaxService and Calculator.
 */
public class TaxServiceTest {

    private static void assertClose(double expected, double actual, String label) {
        if (Math.abs(expected - actual) > 1e-6) {
            throw new AssertionError(label + ": expected " + expected + " but got " + actual);
        }
    }

    public void testComputeTax() {
        TaxService service = new TaxService();
        double tax = service.computeTax(100.0, 0.08);
        assertClose(8.0, tax, "testComputeTax");
    }

    public void testComputeTotalWithTax() {
        TaxService service = new TaxService();
        double total = service.computeTotalWithTax(200.0, 0.10);
        assertClose(220.0, total, "testComputeTotalWithTax");
    }

    public void testComputeNetAfterDiscountAndTax() {
        TaxService service = new TaxService();
        double net = service.computeNetAfterDiscountAndTax(100.0, 0.20, 0.10);
        assertClose(88.0, net, "testComputeNetAfterDiscountAndTax");
    }

    public static void main(String[] args) {
        TaxServiceTest suite = new TaxServiceTest();
        suite.testComputeTax();
        suite.testComputeTotalWithTax();
        suite.testComputeNetAfterDiscountAndTax();
        System.out.println("All TaxServiceTest checks passed (3/3).");
    }
}
