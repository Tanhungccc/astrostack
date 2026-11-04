#include <stdio.h>
#include <math.h>

int main() {
    float a, b, c, discriminant, root1, root2;

    printf("Enter the Values of a : ");
    scanf("%f", &a);
    printf("Enter the Values of b : ");
    scanf("%f", &b);
    printf("Enter the Values of c : ");
    scanf("%f", &c);

    discriminant = b * b - 4 * a * c;

    if (discriminant > 0) {
        root1 = (-b + sqrt(discriminant)) / (2 * a);
        root2 = (-b - sqrt(discriminant)) / (2 * a);
        printf("\nThe roots of equation are\n");
        printf("First Root : %.2f\n", root1);
        printf("Second Root : %.2f\n", root2);
    } else if (discriminant == 0) {
        root1 = -b / (2 * a);
        printf("\nThe equation has one real root: %.2f\n", root1);
    } else {
        printf("\nThe equation has no real roots.\n");
    }

    return 0;
}
