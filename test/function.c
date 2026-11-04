
#include <stdio.h>


int add (int a, int b); // function prototype (precompiled declaration) for add function

 
int main(void) {


    printf("enter the first integer: ");
    int first=0, second=0; 
    
    if (scanf("%d", &first) != 1) {
        printf("Invalid input. Please enter an integer.\n");
        return 1; // Exit the program with an error code
    }
    printf ("enter the second integer: ");
    if (scanf("%d", &second) != 1) {
        printf("Invalid input. Please enter an integer.\n");
        return 1; // Exit the program with an error code
    }
    
    

    printf("Sum = %d\n", add(first, second));
    return 0;
}
int add(int a, int b) { // function definition - returns the sum of its parameters
    return a + b;
}