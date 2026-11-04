#include <stdio.h>

float avg(int a, int b); // function prototype


int main() {
    int a=0, b=0;
    printf("Enter the first integer: ");
    scanf("%d", &a);
    printf("Enter the second integer: ");
    scanf("%d", &b);
    float average = avg(a, b); // function call - passing the values of a and b as arguments to the avg function
    printf("Average = %.2f\n", average);
    return 0;
}



float avg(int a, int b) {
    return (float)(a + b) / 2;
}