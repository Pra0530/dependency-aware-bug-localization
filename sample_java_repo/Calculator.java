/**
 * Basic arithmetic and percentage helpers used by financial services.
 */
public class Calculator {

    public double add(double a, double b) {
        return a + b;
    }

    public double multiply(double a, double b) {
        return a * b;
    }

    public double applyDiscount(double amount, double discountRate) {
        if (discountRate < 0.0 || discountRate > 1.0) {
            throw new IllegalArgumentException("Discount rate must be between 0.0 and 1.0");
        }
        return multiply(amount, 1.0 - discountRate);
    }

    public double roundCents(double value) {
        return Math.round(value * 100.0) / 100.0;
    }
}
