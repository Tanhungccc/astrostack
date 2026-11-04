#include <stdio.h>

void printseperator (void) {
    for (int i = 0; i < 40; i++) {
        printf("-");
    }
}
int main() {
    printseperator();
    printf("\n");
    printseperator();
    printf("\n");
    printseperator();
    printf("\n");
    return 0;
}