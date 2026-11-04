#include <stdio.h>
int main() {
    int month = 0;
    printf("Enter the month (1-12): ");
    scanf("%d", &month);
    if (month == 1 || month == 3 || month == 5 || month == 7 || month == 8 || month == 10 || month == 12) {
        printf("The number of days in month %d is 31.\n", month);
    } else if (month == 4 || month == 6 || month == 9 || month == 11) {
        printf("The number of days in month %d is 30.\n", month);
    } else if (month == 2) {
        printf("The number of days in month %d is 28.\n", month);
    } else {
        printf("Invalid month entered.\n");
    }
    return 0;
}