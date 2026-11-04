#include <stdio.h>
double celciusToFahrenheit(double celsius) ;//prototype
int main() {
    double tempC = 0.0;
    printf("Enter temperature in Celsius: ");
    scanf("%lf", &tempC);
   printf("%.1f C = %.1f F\n", tempC, celciusToFahrenheit(tempC));
}
double celciusToFahrenheit(double c) {
    return (c * 9.0 / 5.0) + 32;  
}               