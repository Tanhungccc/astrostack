#include <stdio.h>
int main() {
    int int1 = 0, int2 = 0, int3 = 0;
    printf("Enter the first number: ");
    scanf("%d", &int1);
    printf("Enter the second number: ");
    scanf("%d", &int2);
    if (int1 > int2) {
        printf("The first number is greater than the second number.\n");
    } else if (int1 < int2) {
        printf("The first number is less than the second number.\n");
    } else {
        printf("Both numbers are equal.\n");
    }

    printf(".......\n");
    printf("Enter the third number: ");
    scanf("%d", &int3);
    if ( int3 % 2 == 0) {
        if (int3 == 0) {
            printf("The third number is zero.\n");
        } else {
            printf("The third number is even.\n");
        }
    } else {
        printf("The third number is odd.\n");
    }
    return 0;
}