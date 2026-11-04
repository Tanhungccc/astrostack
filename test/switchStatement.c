#include <stdio.h>
int main() {
    int month = 0;
    printf("Enter the month (1-12): ");
    scanf("%d", &month);
    switch (month) {
        case 1:
        case 3:
        case 5:
        case 7:
        case 8:
        case 10:
        case 12:
            printf("The number of days in month %d is 31.\n", month);
            break;
        case 4:
        case 6:
        case 9:
        case 11:
            printf("The number of days in month %d is 30.\n", month);
            break;
        case 2:
            printf("The number of days in month %d is 28.\n", month);
            break;
        default:
            printf("Invalid month entered.\n");
            break;
    }
    return 0;
}