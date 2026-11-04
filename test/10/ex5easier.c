#include <stdio.h>
#define PI 3.1416

int main() {
    float radius, diameter, circumference, area = 0;
    char unit[10];

    printf("Enter measurement unit: ");
    scanf("%s", unit);


    printf("Enter the radius of a circle: ");
    scanf("%f", &radius);

    diameter = 2 * radius;
    circumference = 2 * PI * radius;
    area = PI * radius * radius;

    printf("Diameter of circle = %.2f %s\n", diameter, unit);
    printf("Circumference of circle = %.2f %s\n", circumference, unit);
    printf("Area of circle = %.2f sq. %s\n", area, unit);

    return 0;
}
