#include <stdio.h>

int main () {
    int years = 0;
    printf("input a years: ");
    scanf("%d",&years);
    if (years % 4 == 0 && years % 100 != 0 || years % 400 == 0) {
        printf("%d is a leap year", years);
    } else {
        printf("%d is not a leap year", years);
    }
    return 0;
}