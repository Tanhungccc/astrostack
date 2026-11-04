#include <stdio.h>
#define Pi 3.14159265358979323846264

float diameter(float r);// function prototype
float circumference(float r);// function prototype
float area(float r);//  function prototype

int main(){
    float converter[] = {1, 100, 1000, 0.001};// conversion factors for meters, centimeters, millimeters, and kilometers
    float radius=0;// variable to store the radius of the circle
    int initial_unit = 0;// variable to store the initial unit of measurement
    int final_unit = 0;// variable to store the final unit of measurement
    printf("This program calculates the diameter, circumference and area of a circle given its radius.\n\n");
    printf("Enter the radius: ");
    scanf("%f", &radius);
    printf("which unit did you enter the radius in?\n1. meters\n2. centimeters\n3. millimeters\n4. kilometers\n");
    printf("Enter the number corresponding to the unit: \n");
    scanf("%d", &initial_unit);
    printf("which unit you want to convert to?\n1. meters\n2. centimeters\n3. millimeters\n4. kilometers\n");
    printf("Enter the number corresponding to the unit: \n");
    scanf("%d", &final_unit);
    radius = radius * converter[initial_unit - 1] / converter[final_unit - 1];// convert the radius to the desired unit of measurement
    printf("The diameter of the circle is: %.6f\n", diameter(radius));
    printf("The circumference of the circle is: %.6f\n", circumference(radius));
    printf("The area of the circle is: %.6f\n", area(radius));
    
    return 0;
}


float diameter(float r){// function definition
    return (2*r);
}
float circumference(float r){// function definition
    return (2*Pi*r);
}
float area(float r){// function definition
    return (Pi*r*r);
}