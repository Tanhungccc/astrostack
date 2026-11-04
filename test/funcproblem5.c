#include <stdio.h>


int isEven(int n); // function prototype


int main() {
    int a;
    printf("Enter an integer: ");
    scanf("%d", &a);
    printf("%d is %s\n", a, isEven(a) ? "even" : "odd"); // ternary operator to print whether the number is even or odd
    return 0;

}

   
 int isEven(int n) { // function definition - returns 1 if n is even, 0 if n is odd
    return (n % 2 == 0) ? 1 : 0; // ternary operator to check if n is even or odd
}
