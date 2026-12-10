import java.util.Objects;

/**
 * Computes tax and net totals using Calculator.
 */
public class TaxService {

    private final Calculator calculator;

    public TaxService() {
        this(new Calculator());
    }

    public TaxService(Calculator calculator) {
        this.calculator = Objects.requireNonNull(calculator, "calculator must not be null");
    }

    public double computeTax(double subtotal, double taxRate) {
        if (subtotal < 0.0 || taxRate < 0.0) {
            throw new IllegalArgumentException("Subtotal and taxRate must be non-negative");
        }
        double rawTax = calculator.multiply(subtotal, taxRate);
        return calculator.roundCents(rawTax);
    }

    public double computeTotalWithTax(double subtotal, double taxRate) {
        double tax = computeTax(subtotal, taxRate);
        return calculator.roundCents(calculator.add(subtotal, tax));
    }

    public double computeNetAfterDiscountAndTax(double subtotal, double discountRate, double taxRate) {
        double discounted = calculator.applyDiscount(subtotal, discountRate);
        return computeTotalWithTax(discounted, taxRate);
    }
}
