#include <stdio.h>


int add(int a, int b); // function prototype

int main() {
    int n;
    printf("Enter a first integer: ");
    scanf("%d", &n);
    int m;
    printf("Enter a seco  nd integer: ");
    scanf("%d", &m);
    printf("Sum = %d\n", add(n, m)); // function call - passing the value of n and m as arguments to the add function
    return 0;
}




int add(int a, int b) { // function definition - returns the sum of two integers
    return a + b;
}
