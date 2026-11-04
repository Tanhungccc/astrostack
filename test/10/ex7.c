#include <stdio.h>

int main() {
    float distance, cost;

    printf("Enter total distance in km: ");
    scanf("%f", &distance);

    if (distance <= 1) {
        cost = 10000;
    } else if (distance <= 30) {
        cost = 10000 + (distance - 1) * 5000;
    } else {
        cost = 10000 + (30 - 1) * 5000 + (distance - 30) * 3000;
    }
    printf("The total cost that a passenger has to pay: %.2f VND\n", cost);
    return 0;
}
